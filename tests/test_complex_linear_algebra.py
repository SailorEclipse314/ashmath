"""Checks forms, complex structures, antilinear maps and complex LinearMaps: python tests/test_complex_linear_algebra.py"""

from checks import close, method_examples, raises, run
from ashmath import *

u, v = Vector(1 + 2 * I, 3 - I), Vector(I, 2 + I / 3)


def test_forms():
    B = SesquilinearForm([[2, 1 + I], [1 - I, 3]])
    a, b = 2 - I, Num("0.5") + 3 * I
    close(B(a * u, b * v), a.conjugate() * b * B(u, v))
    close(B(u, v), inner(u, v, B.matrix))
    close(B(v, u), B(u, v).conjugate())
    assert B == SesquilinearForm(lambda x, y: inner(x, y, B.matrix), 2) == SesquilinearForm.from_quadratic(B, 2)
    raises(ValueError, SesquilinearForm, dot, 2)                    # bilinear
    raises(ValueError, SesquilinearForm, lambda x, y: inner(x, y))
    raises(ValueError, SesquilinearForm, [[1, 2]])
    raises(ValueError, SesquilinearForm.from_quadratic, lambda x: abs(x[0]) ** 4, 1)
    raises(ValueError, SesquilinearForm.from_quadratic, lambda x: x[0] ** 2, 1)
    raises(ValueError, B, Vector(1, 2, 3))
    C = SesquilinearForm([[1, 2], [I, 4 * I]])
    H, K = C.hermitian_parts()
    assert H.is_hermitian() and K.is_hermitian() and not C.is_hermitian()
    close((H + I * K).matrix, C.matrix)
    assert (I * H).is_skew_hermitian() and not H.is_skew_hermitian()
    raises(ValueError, C.signature)


def test_signature():
    G = Matrix([[1, 2 * I, 0], [-2 * I, 1, 1], [0, 1, 0]])
    B = SesquilinearForm(G)
    # Sylvester's law of inertia: the signs survive a change of basis
    P = [Vector(1, I, 2), Vector(0, 1 - I, 1), Vector(3, 0, I)]
    assert B.signature() == B.in_basis(P).signature()
    values = eigenvalues(G)
    assert B.signature() == (sum(x > 0 for x in values), sum(x < 0 for x in values), 0)
    basis_ = B.orthogonal_basis()
    plus, minus, _ = B.signature()
    close(B.gram_matrix(basis_), Matrix.diagonal([1] * plus + [-1] * minus), 40)
    assert SesquilinearForm([[1, I], [-I, 1]]).signature() == (1, 0, 1)
    assert SesquilinearForm.standard(1, 3).signature() == (1, 3, 0)
    assert SesquilinearForm([[0]]).signature() == (0, 0, 1)
    third = Num(1) / 3
    assert SesquilinearForm([[third, third * I], [-third * I, third]]).signature() == (1, 0, 1)
    assert SesquilinearForm([["1e-40", 0], [0, 1]]).signature()[0] >= 1


def test_form_subspaces():
    B = SesquilinearForm([[1, I], [-I, 1]])
    assert B.radical() == span(Vector(1, I)) or B.radical() == span(Vector(-I, 1))
    assert all(not B(x, y) for x in B.radical() for y in (u, v)) and not B.is_nondegenerate()
    M = SesquilinearForm.standard(1, 1)
    light = span(Vector(1, 1))
    assert M.orthogonal_complement(light) == light and M.orthogonal_complement(Vector(1, 0)) == span(Vector(0, 1))
    W = span(Vector(1, I, 0), Vector(0, 1, I))
    assert SesquilinearForm.standard(3).orthogonal_complement(W) == W.complement()
    assert M.orthogonal_complement(Subspace([], 2)).dim == 2


def test_form_maps():
    B = SesquilinearForm([[2, I], [-I, 3]])
    T = Matrix([[1, 2 * I], [3, 4]])
    close(B(B.adjoint(T)(u), v), B(u, T @ v))
    close(B.gram_matrix(B.gram_schmidt(u, v)), Matrix.identity(2))
    assert len(B.gram_schmidt(u, 2 * I * u, v)) == 2
    raises(ValueError, SesquilinearForm.standard(1, 1).gram_schmidt, u)
    boost = Matrix([[cosh(1), sinh(1)], [sinh(1), cosh(1)]])
    M = SesquilinearForm.standard(1, 1)
    assert M.is_isometry(boost) and M.is_isometry(I * boost) and not SesquilinearForm.standard(2).is_isometry(boost)


def test_takagi():
    third = Num(1) / 3
    for A in (Matrix([[1, I], [I, -1]]), Matrix([[1 + I, 2], [2, 3 - I]]), Matrix([[0, 1], [1, 0]]), Matrix([[0, 0], [0, 0]]),
              Matrix([[I, 0, 0], [0, I, 0], [0, 0, 1]]), Matrix([[third, I * third, 1], [I * third, -third, 0], [1, 0, I]]),
              Matrix([[5 * I]])):
        U, values = takagi(A)
        assert U.is_unitary() and values == sorted(values, reverse=True) and min(values) >= 0
        close(U @ Matrix.diagonal(values) @ U.T, A, 40)
        close(values, svd(A)[1], 23)                           # half the digits where one is 0
    raises(ValueError, takagi, Matrix([[1, I], [-I, 1]]))


def test_realify():
    A, B = Matrix([[1 + I, 2], [3 * I, 4 - I]]), Matrix([[I, 0], [1, 2 - I]])
    close(realify(A @ B), realify(A) @ realify(B))
    close(realify(A @ u), realify(A) @ realify(u))
    assert realify(A.H) == realify(A).T and complexify(realify(A)) == A and complexify(realify(u)) == u
    close(det(realify(A)), abs(det(A)) ** 2)
    raises(ValueError, complexify, Matrix([[1, 0], [0, 2]]))
    raises(ValueError, complexify, Vector(1, 2, 3))
    raises(ValueError, complexify, Vector(I, 1))


def test_complex_structures():
    raises(ValueError, ComplexStructure, Matrix.identity(2))
    raises(ValueError, ComplexStructure, Matrix([[I]]))
    raises(ValueError, ComplexStructure, Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 0]]))
    P = Matrix([[1, 2, 0, 1], [0, 1, 1, 0], [3, 0, 1, 0], [0, 0, 1, 1]])
    J = ComplexStructure(P @ ComplexStructure.standard(2).matrix @ inverse(P))
    x = Vector(1, 2, 3, 4)
    assert J.dim == 2 and len(J.basis) == 2
    close(J.to_real(J.to_complex(x)), x)
    close(J.to_complex(J.multiply(2 - 3 * I, x)), (2 - 3 * I) * J.to_complex(x))
    T = Matrix([[1, 0, 2, 0], [0, 1, 0, 0], [5, 0, 0, 1], [0, 1, 1, 0]])
    linear, antilinear = J.split(T)
    close(linear + antilinear, T)
    assert J.is_complex_linear(linear) and not J.is_complex_linear(T)
    close(antilinear @ J.matrix, -J.matrix @ antilinear)
    close(J.to_complex(linear @ x), J.complex_matrix(linear) @ J.to_complex(x))
    raises(ValueError, J.complex_matrix, T)
    plus, minus = J.eigenspaces()
    assert plus.dim == minus.dim == 2 and (plus + minus).dim == 4 and plus.conjugate() == minus
    close(J.matrix @ plus.basis[0], I * plus.basis[0])


def test_metric_and_symplectic():
    J = ComplexStructure([[1, -2], [1, -1]])
    assert not J.is_compatible()
    raises(ValueError, J.hermitian_form)
    g = J.compatible_metric()
    assert J.is_compatible(g)
    h = J.hermitian_form(g)
    assert h.is_positive_definite()
    x, y = Vector(1, 2), Vector(-3, 5)
    value = h(J.to_complex(x), J.to_complex(y))
    close(value.real, (x @ g).dot(y))
    close(value.imag, (x @ J.fundamental_form(g)).dot(y))
    close(J.fundamental_form(g).T, -J.fundamental_form(g))
    W = Matrix([[0, 2, 0, 1], [-2, 0, 3, 0], [0, -3, 0, 1], [-1, 0, -1, 0]])
    K = ComplexStructure.from_symplectic(W)
    metric = W @ K.matrix
    assert metric.is_symmetric() and metric.is_positive_definite() and K.is_compatible((metric + metric.T) / 2)
    close(K.fundamental_form((metric + metric.T) / 2), W)
    raises(ValueError, ComplexStructure.from_symplectic, Matrix.identity(2))
    raises(ValueError, ComplexStructure.from_symplectic, Matrix.zeros(2))


def test_antilinear():
    T, S = AntilinearMap([[1, I], [2, 3 - I]]), AntilinearMap([[I, 0], [1, 1]])
    L = LinearMap([[1, I], [0, 2]])
    close(T(I * u + v), -I * T(u) + T(v))
    close((T @ S)(u), T(S(u)))
    close((T @ L)(u), T(L(u)))
    close((L @ T)(u), L(T(u)))
    close((I * T)(u), I * T(u))
    close(T.inverse()(T(u)), u)
    close(inner(T.adjoint()(u), v), inner(T(v), u))
    raises(ValueError, AntilinearMap, lambda v: v, 2)
    raises(ValueError, LinearMap, lambda v: v.conjugate(), 2)
    raises(ValueError, LinearMap, lambda v: Vector(v[0].real), 1)
    Y = AntilinearMap([[0, -1], [1, 0]])
    assert Y.is_quaternionic_structure() and Y.is_antiunitary() and Y.fixed_vectors() == []
    # every real structure has as many fixed vectors as the dimension
    P = Matrix([[1, I], [2, 1]])
    C = AntilinearMap(P @ inverse(P).conjugate())
    assert C.is_real_structure() and len(C.fixed_vectors()) == 2
    for w in C.fixed_vectors():
        close(C(w), w)


def test_complex_maps_and_subspaces():
    T = LinearMap([[1, I], [2, 3 - I]])
    close(inner(T.adjoint()(u), v), inner(u, T(v)))
    G, K = SesquilinearForm([[2, I], [-I, 3]]), SesquilinearForm([[1, 0], [0, 5]])
    close(K(T.adjoint(G, K)(u), v), G(u, T(v)))
    close(T.adjoint(G).matrix, G.adjoint(T).matrix)
    R = LinearMap([[0, -1], [1, 0]])
    assert R.is_unitary() and R.is_normal() and not R.is_self_adjoint() and R.determinant() == 1 and not R.trace()
    for value, space in R.eigenspaces():
        close(R(space.basis[0]), value * space.basis[0])
        assert R.is_invariant(space) and not space.is_real()
    assert not R.is_invariant(span(Vector(1, 0))) and R == LinearMap(R.matrix) and R != 2 * R
    assert LinearMap([[1, 2]]).adjoint().shape == (2, 1) and not LinearMap([[1, 2]]).is_normal()
    A = LinearMap([[1, I], [-I, 1]])
    assert A.kernel().dim == A.image().dim == 1 and A.kernel() == A.image().complement()
    S = span(Vector(1, I, 0), Vector(0, 1, I))
    assert S + S.conjugate() == span(*Matrix.identity(3).entries) and (S & S.conjugate()).is_real()
    assert Matrix([[1, I]]).conjugate() == Matrix([[1, -I]]) and Vector(I, 1).conjugate() == Vector(-I, 1)


def test_method_examples():
    method_examples(SesquilinearForm, ComplexStructure, AntilinearMap, LinearMap, Subspace)


if __name__ == "__main__":
    run(globals())
