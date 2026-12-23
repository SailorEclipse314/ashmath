"""Quaternion matrices, dual quaternions and motions in space.

Quaternions themselves are in test_abstract_algebra.py.
Run it with: python tests/test_quaternions.py
"""

import random

from checks import close, raises, run

from ashmath import (
    CayleyDickson, DualQuaternion, I, Matrix, Num, QuaternionMatrix, Vector, det,
    octonion, pi, quaternion, quaternion_from_matrix, rigid_motion, rotation_quaternion, sclerp,
    screw_motion, slerp, sqrt)

i, j, k = (CayleyDickson.unit(n, 4) for n in (1, 2, 3))


def some(rng, size=9):
    return quaternion(*[rng.randint(-size, size) for _ in range(4)])


def matrix(rng, rows, cols):
    return QuaternionMatrix([[some(rng) for _ in range(cols)] for _ in range(rows)])


def flat(x):
    """All the numbers in a quaternion, dual quaternion or matrix of them."""
    if isinstance(x, QuaternionMatrix):
        return [c for r in x for q in r for c in q]
    return list(x)


def near(a, b, digits=45):
    close(flat(a), flat(b), digits)


def slow_product(A, B):
    """Straight from the definition."""
    return QuaternionMatrix([[sum((A[r, m] * B[m, c] for m in range(A.shape[1])), quaternion(0))
                              for c in range(B.shape[1])] for r in range(A.shape[0])])


def test_matrix_arithmetic():
    rng = random.Random(1)
    A, B, C = matrix(rng, 2, 3), matrix(rng, 3, 4), matrix(rng, 3, 4)
    q = some(rng)
    assert A * B == A @ B == slow_product(A, B)
    assert A * (B + C) == A * B + A * C and A * (B - C) == A * B - A * C
    assert (A * B).H == B.H * A.H and (A * B).T != B.T * A.T
    assert (A * B).complex_matrix() == A.complex_matrix() * B.complex_matrix()
    assert QuaternionMatrix.from_complex(A.complex_matrix()) == A
    raises(ValueError, QuaternionMatrix.from_complex, [[1, 0], [0, 2]])
    assert (q * A)[1, 2] == q * A[1, 2] and (A * q)[1, 2] == A[1, 2] * q and q * A != A * q
    assert (A * q) * B == A * (q * B)
    near(A * q / q, A)
    S = matrix(rng, 3, 3)
    assert S**0 == QuaternionMatrix.identity(3) and S**3 == S * S * S
    assert S.trace() == S[0, 0] + S[1, 1] + S[2, 2]
    raises(ValueError, lambda: A * A)
    raises(ValueError, lambda: A + B)
    raises(ValueError, QuaternionMatrix, [[octonion(1, 2, 3, 4, 5)]])
    raises(ValueError, QuaternionMatrix, [[1, 2], [3]])


def test_matrix_mixing():
    A, R = QuaternionMatrix([[1, i], [j, k]]), Matrix([[1, 2], [3, 4]])
    assert R * A == R @ A == QuaternionMatrix(R) * A and A * R == A * QuaternionMatrix(R)
    assert A + R == R + A and R - A == -(A - R)
    assert 2 * A == A + A == A * Num(2) and I * A == i * A and A * I == A * i
    assert A * Vector(1, 1) == QuaternionMatrix([1 + i, j + k])
    assert QuaternionMatrix([1, j]).shape == (2, 1)
    assert repr(A) == "QuaternionMatrix([[1, i],\n                  [j, k]])", repr(A)


def test_matrix_inverse():
    rng = random.Random(2)
    for n in (1, 2, 4):
        A, B = matrix(rng, n, n), matrix(rng, n, n)
        one = QuaternionMatrix.identity(n)
        near(A * A.inverse(), one)
        near(A.inverse() * A, one)
        near(A**-2 * A * A, one)
        near(A * A.solve(B), B)
        close((A * B).study_determinant(), A.study_determinant() * B.study_determinant())
    q = some(rng)
    close(QuaternionMatrix([[q]]).study_determinant(), q.norm())
    R = Matrix([[2, 1], [7, 5]])
    close(QuaternionMatrix(R).study_determinant(), det(R)**2)
    # [[1, i], [j, k]] has an inverse, but its transpose does not: i * j = k
    A = QuaternionMatrix([[1, i], [j, k]])
    ranks = A.rank(), A.T.rank()
    assert sorted(ranks) == [1, 2], ranks
    singular = A if ranks[0] == 1 else A.T
    assert singular.study_determinant() == 0 and not singular.is_invertible()
    raises(ZeroDivisionError, singular.inverse)


def test_null_space():
    rng = random.Random(3)
    A = matrix(rng, 4, 2) * matrix(rng, 2, 5)
    found = A.null_space()
    assert A.rank() == 2 and len(found) == 3
    assert QuaternionMatrix.from_columns(found).rank() == 3
    for x in found:
        close(flat(A * x), [0] * 16, 40)
    assert matrix(rng, 3, 3).null_space() == []


def test_eigenvalues():
    rng = random.Random(4)
    for A in (matrix(rng, 2, 2), matrix(rng, 3, 3), QuaternionMatrix([[0, 1], [-1, 0]])):
        values, found = A.eigenvalues(), A.eigenvectors()
        assert len(values) == len(A) and all(c.imag >= 0 for c in values)
        close(values, [c for c, times, _ in found for _ in range(times)])
        for c, times, vectors in found:
            for x in vectors:
                near(A * x, x * c, 42)
        P, D = A.diagonalize()
        near(P * D * P.inverse(), A, 42)
        # the real part of the trace doesn't change
        close(sum(c.real for c in values), A.trace().real)
    close(QuaternionMatrix([[quaternion(1, 2, 3, 6)]]).eigenvalues(), [Num(1, 7)])
    B = matrix(rng, 3, 3)
    H = B + B.H
    assert H.is_hermitian() and not B.is_hermitian()
    values = H.eigenvalues()
    assert len(values) == 3 and all(c.is_real() for c in values)
    close(sum(values), H.trace().real)
    # the same one several times
    c, times, vectors = QuaternionMatrix.diagonal([2, 2]).eigenvectors()[0]
    assert c == 2 and times == 2 and len(vectors) == 2
    close(QuaternionMatrix.diagonal([j, k]).eigenvalues(), [I, I])
    near(QuaternionMatrix.diagonal([j, k]).diagonalize()[1], QuaternionMatrix.diagonal([i, i]))
    J = QuaternionMatrix([[3, j], [0, 3]])
    assert J.eigenvalues() == [3, 3]
    raises(ValueError, J.diagonalize)


def test_matrix_exp_and_size():
    rng = random.Random(5)
    q = quaternion(1, 2, -1, 3)
    near(QuaternionMatrix([[q]]).exp(), QuaternionMatrix([[q.exp()]]))
    B = matrix(rng, 2, 2) / 10
    U = (B - B.H).exp()                                  # sp(n) to Sp(n)
    assert U.is_unitary() and not B.is_unitary()
    close(U.singular_values(), [1, 1])
    A = matrix(rng, 3, 2)
    s = A.singular_values()
    assert len(s) == 2 and s[0] >= s[1] > 0
    close(sum(x * x for x in s), sum(q.norm() for r in A for q in r))
    close(s[0]**2 * s[1]**2, sqrt((A.H * A).study_determinant()))
    close(A.H.singular_values(), s)
    close((matrix(rng, 2, 1) * matrix(rng, 1, 2)).singular_values()[1], 0)


def test_from_rotation_matrix():
    rng = random.Random(6)
    for q in [quaternion(1), i, j, k, i + j, 1 + k, quaternion(Num("1e-20"), 1, 2, 3)] \
            + [some(rng) for _ in range(20)]:
        found = quaternion_from_matrix(q.rotation_matrix())
        close(abs(found), 1)
        close(found.rotation_matrix(), q.rotation_matrix())
        assert found.real >= 0
    raises(ValueError, quaternion_from_matrix, Matrix.diagonal([1, 1, -1]))
    raises(ValueError, quaternion_from_matrix, [[1, 1, 0], [0, 1, 0], [0, 0, 1]])


def test_dual_quaternion_arithmetic():
    rng = random.Random(7)
    a, b, c = (DualQuaternion(some(rng), some(rng)) for _ in range(3))
    e = DualQuaternion(0, 1)
    assert e * e == 0 and e * i == i * e and e * a == a * e
    assert (a * b) * c == a * (b * c) and a * (b + c) == a * b + a * c and a * b != b * a
    assert (a * b).conjugate() == b.conjugate() * a.conjugate()
    assert (a * b).norm() == a.norm() * b.norm()
    assert not any(a.norm().real.vector) and not any(a.norm().dual.vector)
    near(a * a.inverse(), DualQuaternion(1))
    near(a / b * b, a)
    near(a**-3 * a * a * a, DualQuaternion(1))
    close(flat(a.unit().norm()), [1] + [0] * 7)
    near(a.ln().exp(), a)
    near((a**Num("0.5"))**2, a)
    raises(ZeroDivisionError, e.inverse)
    raises(ValueError, e.ln)
    assert repr(DualQuaternion(1 + i, j - k)) == "1 + i + e*(j - k)"
    assert repr(DualQuaternion(0, i)) == "e*(i)" and repr(DualQuaternion(j)) == "j"
    assert hash(DualQuaternion(j)) == hash(j) and DualQuaternion(j) == j


def test_exp_of_dual_quaternions():
    rng = random.Random(8)
    for x in (DualQuaternion(some(rng, 2), some(rng, 2)), DualQuaternion(2, j),
              DualQuaternion(Num("1e-30") * i, 1 + i + j)):
        total, term = DualQuaternion(1), DualQuaternion(1)
        for n in range(1, 120):                          # the series
            term = term * x * (Num(1) / n)
            total = total + term
        near(x.exp(), total, 43)
    # around -1, where the axis can be anything
    for x in (DualQuaternion(-1), DualQuaternion(-1, i + 2 * j), DualQuaternion(-2, 3 + k)):
        near(x.ln().exp(), x)


def test_motions():
    rng = random.Random(9)
    turn = rotation_quaternion([0, 0, 1], pi() / 2)
    D = rigid_motion(turn, [1, 0, 0])
    close(D.move([1, 0, 0]), Vector(1, 1, 0))
    close(D.translation(), Vector(1, 0, 0))
    near(D.rotation(), turn)
    for _ in range(5):
        q, r = some(rng), some(rng)
        t, u, x = (Vector(*[rng.randint(-9, 9) for _ in range(3)]) for _ in range(3))
        D, E = rigid_motion(q, t), rigid_motion(r.rotation_matrix(), u)
        close(D.move(x), q.rotate(x) + t)
        close((D * E).move(x), D.move(E.move(x)))
        close((3 * D).move(x), D.move(x))                # its size doesn't matter
        close(D.inverse().move(D.move(x)), x)
        near(D.inverse(), D.conjugate())
        close((D * E).matrix(), D.matrix() * E.matrix())
        close(D.matrix() * Vector(*x, 1), Vector(*D.move(x), 1))
        close(rigid_motion(D.matrix()).matrix(), D.matrix())
    assert rigid_motion(1, [1, 2, 3]).move([1, 1, 1]) == Vector(2, 3, 4)
    raises(ValueError, rigid_motion, 0)
    raises(ValueError, rigid_motion, 1, [1, 2])
    raises(ValueError, rigid_motion, Matrix.identity(4), [1, 0, 0])
    raises(ValueError, DualQuaternion(0, 1).move, [1, 0, 0])


def test_screws():
    assert screw_motion([0, 0, 1], pi(), 5, point=[1, 0, 0]).move([0, 0, 0]) == Vector(2, 0, 5)
    axis, point = Vector(2, -1, 2) / 3, Vector(1, 4, 1)    # the point is at right angles to it
    for angle in (Num("0.3"), pi(), Num(5)):
        D = screw_motion([2, -1, 2], angle, -7, point)
        found = D.screw()
        close(found[0], axis)
        close(list(found[1:3]), [angle, -7])
        close(found[3], point)
        close(D.move(point), point - 7 * axis)
        # any other point of the line gives the same motion
        near(screw_motion(axis, angle, -7, point + 3 * axis), D)
    axis, angle, distance, point = rigid_motion(1, [0, 3, 4]).screw()
    assert (angle, distance, point) == (0, 5, Vector(0, 0, 0))
    close(axis, Vector(0, Num("0.6"), Num("0.8")))
    assert rigid_motion(1).screw() == (Vector(1, 0, 0), 0, 0, Vector(0, 0, 0))
    assert screw_motion([0, 0, 1], 2 * pi(), 3).screw()[1:3] == (0, 3)


def test_between_motions():
    rng = random.Random(10)
    D = screw_motion([0, 0, 1], pi() / 2, 4, point=[1, 0, 0])
    half = Num("0.5")
    near(D**half, screw_motion([0, 0, 1], pi() / 4, 2, point=[1, 0, 0]))
    near(sclerp(DualQuaternion(1), D, half), D**half)
    p, q = rigid_motion(some(rng), [1, 2, 3]), rigid_motion(some(rng), [-4, 0, 5])
    for a, b in ((p, q), (p, -q)):                       # -q is the same motion
        close(sclerp(a, b, 0).matrix(), p.matrix())
        close(sclerp(a, b, 1).matrix(), q.matrix())
        middle = sclerp(a, b, half)
        close((middle * p.inverse() * middle).matrix(), q.matrix())
    r, s = rotation_quaternion([1, 2, 3], 1), rotation_quaternion([0, 1, 0], 2)
    near(sclerp(r, s, Num("0.3")).real, slerp(r, s, Num("0.3")))
    # moving without a turn goes straight
    close(sclerp(rigid_motion(1), rigid_motion(1, [2, 4, 6]), half).translation(), Vector(1, 2, 3))
    near(sclerp(p, p, half), p)


run(globals())
