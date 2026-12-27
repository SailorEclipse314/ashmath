"""Checks Clifford algebras, gamma matrices and spinors: python tests/test_clifford_algebra.py

Random numbers are put into the laws, and into the same laws for matrices."""

import random

from checks import close, method_examples, raises, run
from ashmath import *

rng = random.Random(4)


def number(A, odd=None):
    x = sum((rng.randint(-3, 3) * b for b in A.basis()), A(0))
    return x if odd is None else x.odd if odd else x.even


def vector(A):
    return A.vector([rng.randint(-4, 4) for _ in A.names])


def near(x, y=0, digits=42):
    assert all(abs(c) < Num(10) ** -digits for c in (x - y)._parts.values()), f"{x} is not {y}"


def commuting(gammas):
    n = len(gammas)
    zero = Matrix.zeros(gammas[0].shape[0])
    assert all(gammas[i] @ gammas[j] + gammas[j] @ gammas[i] == zero for i in range(n) for j in range(i))


def test_laws():
    for A in (CliffordAlgebra(3), CliffordAlgebra(1, 3), CliffordAlgebra(2, 1, 1), CliffordAlgebra.with_squares([2, -3, "0.5"])):
        for _ in range(4):
            x, y, z, a, b = number(A), number(A), number(A), vector(A), vector(A)
            assert x * (y * z) == (x * y) * z and (x + y) * z == x * z + y * z and x - x == 0
            assert (x * y).reverse() == y.reverse() * x.reverse() and (x * y).involution() == x.involution() * y.involution()
            assert (x * y).conjugate() == y.conjugate() * x.conjugate() and x.reverse().involution() == x.conjugate()
            assert a * b == (a | b) + (a ^ b) and a ^ a == 0 and (a * a).scalar == a * a
            assert (x ^ y) ^ z == x ^ (y ^ z) and a.contract(b ^ x) == (a | b) * x - (b ^ a.contract(x))
            assert x.even + x.odd == x and sum((x.grade(k) for k in range(5)), A(0)) == x
    flat, G = CliffordAlgebra(0, 0, 4), GrassmannAlgebra(4)
    x, y = number(flat), number(flat)
    assert (x * y)._parts == (G._make(x._parts) * G._make(y._parts))._parts          # all squares 0: Grassmann numbers
    raises(ValueError, CliffordAlgebra, 0)
    raises(ValueError, CliffordAlgebra, 2, names="a")
    raises(ValueError, CliffordAlgebra, 1, -1)
    raises(ValueError, lambda: A.generators()[0] + flat.generators()[0])


def test_names():
    A = CliffordAlgebra(1, 3, names="t x y z")
    t, x, y, z = A.generators()
    assert repr(A) == "CliffordAlgebra(1, 3, names='t x y z')" and eval(repr(A)) == A and A.signature == (1, 3, 0)
    assert eval(repr(CliffordAlgebra.with_squares([2, 0]))).squares == (2, 0) and eval(repr(CliffordAlgebra(2, 0, 1))).squares == (1, 1, 0)
    assert repr(1 - 2 * x * t) == "1 + 2*t*x" and (3 * t * x)[x, t] == -3 and (3 * t * x)["t", "x"] == 3 and (5 * z)[z] == 5
    assert A.dimension == 16 == len(A.basis()) and len(A.basis(2)) == 6 and A.pseudoscalar() == t * x * y * z


def test_inverse():
    for A in (CliffordAlgebra(1), CliffordAlgebra(2), CliffordAlgebra(1, 2), CliffordAlgebra(1, 1, 1), CliffordAlgebra(3, 2)):
        for _ in range(3):
            x, y = number(A), number(A) + 7
            close((x * y).det(), x.det() * y.det(), 40)
            if y.det():
                near(y * y.inverse(), 1)
                near(y.inverse() * y, 1)
                near(x / y * y, x)
        if all(A.squares):
            close(det(x.matrix()), x.det(), 38)
    e = CliffordAlgebra(2).generators()[0]
    raises(ZeroDivisionError, (1 + e).inverse)
    raises(ZeroDivisionError, lambda: e / 0)
    P = PolynomialRing(QQ, "a", "b")
    a, b = P.variables
    x, y = CliffordAlgebra(2, over=P).generators()
    assert (a * x + b * y) ** 2 == a ** 2 + b ** 2 and (a + b * x * y).det() == a ** 2 + b ** 2


def test_functions():
    for A in (CliffordAlgebra(3), CliffordAlgebra(1, 3), CliffordAlgebra(4), CliffordAlgebra(2, 0, 2)):
        B = sum((Num(rng.randint(-9, 9)) / 10 * b for b in A.basis(2)), A(0))
        R = B.exp()
        near(R * R.reverse(), 1, 40)
        near(R * (-B).exp(), 1, 40)
        near((B / 2).exp() ** 2, R, 40)
        if all(A.squares):
            near(R.ln().exp(), R, 38)
            near(R.sqrt() ** 2, R, 38)
            near(R.sqrt(), (R.ln() / 2).exp(), 38)
            near(A.from_matrix(expm(B.matrix())), R, 38)
    x, y = CliffordAlgebra(2).generators()
    near((x * y * pi()).exp(), -1)
    near((2 * x).exp(), cosh(2) + sinh(2) * x)
    near((3 + x) ** Num("0.5") * (3 + x) ** Num("0.5"), 3 + x)
    n = CliffordAlgebra(1, 0, 1).generators()[1]
    near((3 + 2 * n).ln().exp(), 3 + 2 * n)


def test_rotors():
    for G, name in ((CliffordAlgebra(3), "SO(3)"), (CliffordAlgebra(4), "SO(4)"), (CliffordAlgebra(1, 3), "SO+(1,3)"), (CliffordAlgebra(2, 2), "O(2,2)")):
        for _ in range(3):
            M = MatrixGroup(name).random()
            R = G.rotor_from_matrix(M)
            assert abs(det(M) - 1) > 1 or not R.odd
            close(R.rotation_matrix(), M, 36)
            v = vector(G)
            close(R.turn(v).vector(), M @ v.vector(), 36)
    A = CliffordAlgebra(3)
    for M in (Matrix.identity(3), Matrix.diagonal([-1, -1, 1]), Matrix.diagonal([-1, -1, -1]), Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 1]])):
        close(A.rotor_from_matrix(M).rotation_matrix(), M)
    a, b = A.vector(1, 2, 2), A.vector(2, -1, 2)
    R = A.rotor(a, b)
    near(R.turn(a), b)
    near(R.turn(a ^ b), a ^ b)
    q = rotation_quaternion([1, 2, 2], Num("0.7"))                                     # turning around a is minus the dual plane
    S = (-Num("0.35") * (a / 3 * A.pseudoscalar())).exp()
    close(S.rotation_matrix(), q.rotation_matrix())
    raises(ValueError, A.rotor, a, -a)
    raises(ValueError, A.rotor_from_matrix, Matrix.diagonal([1, 1, 2]))
    raises(ValueError, (a + 1).turn, b)
    raises(ValueError, CliffordAlgebra(1, 1).rotor, [1, 0], [0, 1])
    assert not (1 + a).is_versor() and (a * b).is_versor() and not (2 + A.pseudoscalar() * a + b).is_versor()


def test_geometry():
    A = CliffordAlgebra(3)
    a, b, c = A.vector(1, 2, 0), A.vector(0, 1, 3), A.vector(4, 0, 1)
    close((a ^ b).dual().vector(), cross(a.vector(), b.vector()))
    assert (a ^ b ^ c)[A.generators()] == det([list(v.vector()) for v in (a, b, c)])
    shadow = c.project(a ^ b)
    near(shadow + c.reject(a ^ b), c)
    near(c.reject(a ^ b) | a, 0)
    near(shadow ^ a ^ b, 0)
    close(c.project(a).vector(), project(c.vector(), a.vector()))
    line = (a ^ b).meet(b ^ c)
    near(line ^ b, 0)
    assert (a ^ b).is_blade() and len((a ^ b).factors()) == 2 and a.norm() == sqrt(5)
    close(a.unit().norm(), 1)
    x, y, z, w = CliffordAlgebra(4).generators()
    assert not (x * y + z * w).is_blade()
    raises(ValueError, CliffordAlgebra(1, 0, 1).generators()[0].dual)


def test_names_of_algebras():
    table = {(0, 1): "C", (0, 2): "H", (0, 3): "H + H", (1, 0): "R + R", (2, 0): "M2(R)", (1, 1): "M2(R)", (3, 0): "M2(C)", (3, 1): "M4(R)",
             (1, 3): "M2(H)", (4, 0): "M2(H)", (0, 4): "M2(H)", (0, 6): "M8(R)", (0, 7): "M8(R) + M8(R)", (0, 8): "M16(R)", (1, 9): "M32(R)"}
    size = {"R": 1, "C": 2, "H": 4}
    for (p, q), name in table.items():
        assert CliffordAlgebra(p, q).describe() == name, (p, q)
    for p in range(6):
        for q in range(6):
            if p + q:
                parts = CliffordAlgebra(p, q).describe().split(" + ")
                total = sum((int(s[1:s.index("(")]) ** 2 if s[0] == "M" else 1) * size[s.strip(")")[-1]] for s in parts)
                assert total == 2 ** (p + q)
    assert CliffordAlgebra(1, 3).describe(even=True) == "M2(C)" and CliffordAlgebra(1, 1).describe(even=True) == "R + R"


def test_gamma_matrices():
    for p, q in ((2, 0), (0, 3), (1, 4), (5, 1)):
        g = gamma_matrices(p, q)
        commuting(g)
        for k, M in enumerate(g):
            assert M @ M == Matrix.identity(M.shape[0]) * (1 if k < p else -1) and M.H == M * (1 if k < p else -1)
    for basis in ("dirac", "weyl", "majorana"):
        for p, q in ((1, 3), (3, 1)):
            g = gamma_matrices(p, q, basis)
            commuting(g)
            assert [(M @ M)[0, 0] for M in g] == [1] * p + [-1] * q
            five = chirality_matrix(g)
            assert five @ five == Matrix.identity(4) and all(five @ M == M @ five * -1 for M in g)
            if basis == "majorana":
                assert all((c.real if p == 1 else c.imag) == 0 for M in g for r in M.entries for c in r)
    for p in range(6):
        for q in range(6):
            if 0 < p + q < 8:
                if (p - q) % 8 in (0, 1, 2):
                    g = gamma_matrices(p, q, "real")
                    commuting(g)
                    assert [(M @ M)[0, 0] for M in g] == [1] * p + [-1] * q
                    assert all(c.is_real() for M in g for r in M.entries for c in r) and g[0].shape[0] == 2 ** ((p + q) // 2)
                else:
                    raises(ValueError, gamma_matrices, p, q, "real")
    raises(ValueError, gamma_matrices, 2, 2, "weyl")
    raises(ValueError, gamma_matrices, 1, 3, "x")
    raises(ValueError, chirality_matrix, pauli_matrices())
    raises(ValueError, chirality_matrix, [Matrix.identity(2), Matrix.identity(2)])


def test_charge_conjugation():
    for p, q in ((2, 0), (3, 0), (1, 3), (4, 1), (5, 1)):
        g, found = gamma_matrices(p, q), 0
        for sign in (1, -1):
            try:
                C = charge_conjugation_matrix(g, sign)
            except ValueError:
                continue
            found += 1
            close(C.H @ C, Matrix.identity(C.shape[0]))
            for M in g:
                close(C @ M, M.T @ C * sign)
        assert found == (2 if (p + q) % 2 == 0 else 1)
    g = gamma_matrices()
    C = charge_conjugation_matrix(g)
    p = [5, 1, 2, 3]
    u = dirac_spinor(p)
    bar = Vector([sum(u[i].conjugate() * g[0][i, j] for i in range(4)) for j in range(4)])
    other = inverse(C) @ bar
    m = sqrt(Num(11))
    close(slash(p) @ other, other * -m)                                                # an antiparticle


def test_spinor_kinds():
    table = {(1, 0): (2, 1), (1, 1): (4, 1), (1, 2): (4, 2), (1, 3): (8, 4), (1, 4): (8, 8), (1, 5): (16, 8), (1, 6): (16, 16), (1, 9): (64, 16), (1, 10): (64, 32)}
    for (p, q), (dirac, least) in table.items():
        for found in (spinor_kinds(p, q), spinor_kinds(q, p)):
            assert found["Dirac"] == dirac and found["smallest"] == least, (p, q, found)
    assert "Majorana" not in spinor_kinds(1, 4) and spinor_kinds(1, 10)["Majorana"] == 32 and "Weyl" not in spinor_kinds(1, 10)
    raises(ValueError, spinor_kinds, 0, 0)


def test_directions():
    for v in ([1, 2, 2], [2, -1, -2], [0, 0, -3], [Num(10) ** -30, 0, -1], [0, 5, 0]):
        close(direction_of_spinor(spinor_from_direction(v)), Vector(v) / norm(Vector(v)))
    U = MatrixGroup("SU(2)").random()
    s = spinor_from_direction([1, 2, 2])
    close(direction_of_spinor(U @ s), rotation_from_su2(U) @ direction_of_spinor(s), 40)
    raises(ValueError, spinor_from_direction, [0, 0, 0])


def test_dirac_spinors():
    p, m = [7, 2, 3, 0], 6
    metric = [1, -1, -1, -1]
    for basis in ("dirac", "weyl", "majorana"):
        g = gamma_matrices(1, 3, basis)
        for spin in ([0, 0, 1], [0, 0, -1], [1, 2, 2]):
            u, v = dirac_spinor(p, spin, basis=basis), dirac_spinor(p, spin, True, basis)
            close(slash(p, g) @ u, u * m, 40)
            close(slash(p, g) @ v, v * -m, 40)
            b = spinor_bilinears(u, basis)
            close(b["scalar"], 2 * m)
            close(b["pseudoscalar"], 0)
            close(b["vector"], Vector(p) * 2, 40)
            close(spinor_bilinears(v, basis)["scalar"], -2 * m)
            s = b["axial vector"]
            close(sum(k * a * a for k, a in zip(metric, s)), -4 * m * m, 40)             # it is orthogonal to p, with this length
            close(sum(k * a * c for k, a, c in zip(metric, s, p)), 0, 40)
            close(b["tensor"].T, b["tensor"] * -1)
    total = Matrix.zeros(4)                                                            # the sum over both spins
    g = gamma_matrices()
    for spin in ([0, 0, 1], [0, 0, -1]):
        u = dirac_spinor(p, spin)
        total = total + Matrix([[a * b.conjugate() for b in u] for a in u]) @ g[0]
    close(total, slash(p) + Matrix.identity(4) * m, 40)
    light = dirac_spinor([5, 0, 3, 4], [0, 3, 4])                                        # no mass: spin along the motion is right-handed
    close(chirality_matrix() @ light, light, 40)
    close(spinor_bilinears(dirac_spinor([6, 0, 0, 0], [1, 2, 2]))["axial vector"], Vector(0, 4, 8, 8))
    raises(ValueError, dirac_spinor, [1, 2, 0, 0])
    raises(ValueError, dirac_spinor, [-1, 0, 0, 0])
    assert slash(FourVector(5, 0, 0, 3)) == slash([5, 0, 0, 3])


def test_spin_matrix():
    for basis, name in (("dirac", "SO+(1,3)"), ("weyl", "SO+(1,3)"), ("weyl", "O(1,3)")):
        g, L, v = gamma_matrices(1, 3, basis), MatrixGroup(name).random(), Vector(3, 1, 4, 1)
        S = spin_matrix(L, g)
        image = S @ slash(v, g) @ inverse(S)
        mirrored = slash(L @ v, g) * (1 if det(L) > 0 else -1)
        close(image, mirrored, 34)
    g = gamma_matrices(4, 0)
    L = MatrixGroup("SO(4)").random()
    S = spin_matrix(L, g)
    close(S @ slash([1, 2, 3, 4], g) @ inverse(S), slash(L @ Vector(1, 2, 3, 4), g), 36)


def test_method_examples():
    method_examples(CliffordAlgebra, CliffordNumber)


if __name__ == "__main__":
    run(globals())
