"""Checks modules, resolutions, Hilbert series, primary decomposition, fractions and factoring in several variables: python tests/test_commutative_algebra.py

Decompositions are multiplied together again, resolutions checked step by step, and Hilbert series counted."""

import random
from itertools import product

from checks import method_examples, raises, run
from ashmath import *

rng = random.Random(5)
R = PolynomialRing(QQ, "x", "y", "z")
x, y, z = R.variables
S = PolynomialRing(QQ, "a", "b", "c", "d")
a, b, c, d = S.variables


def some(ring, degree=2, size=3):
    """A random polynomial."""
    return sum((rng.randint(-size, size) * prod(v ** k for v, k in zip(ring.variables, m))
                for m in product(range(degree + 1), repeat=len(ring.variables)) if sum(m) <= degree), ring(0))


def prod(parts):
    out = 1
    for p in parts:
        out = out * p
    return out


def dot(coefficients, elements):
    return sum((f * g for f, g in zip(coefficients, elements)), 0 * elements[0])


# -- factoring --

def test_factoring():
    assert repr((x ** 2 - y ** 2).factor()) == "(1, [(x + y, 1), (x - y, 1)])"
    for base in (QQ, GF(101), GF(5), GF(2), GF(9)):
        for names in ("x y", "x y z"):
            P = PolynomialRing(base, *names.split())
            for _ in range(4):
                f = prod(some(P) for _ in range(3)) * P.variables[0]
                if not f:
                    continue
                unit, parts = f.factor()
                assert unit * prod(g ** k for g, k in parts) == f
                for g, _ in parts:
                    assert g.is_irreducible() and len(g.factor()[1]) == 1
    f, g = x ** 3 + y * z + 1, x * y * z - 2
    assert {p for p, _ in (f ** 2 * g).factor()[1]} == {f, g}


# -- modules --

def test_modules():
    M = Submodule(R, [x, y, 0], [0, y, z], [x * y, 0, 1])
    N = Submodule(R, [x, 2 * y, z], [y, 1, 0])
    assert [x, 2 * y, z] in M and [1, 0, 0] not in M
    v = [some(R) for _ in range(3)]
    rest = M.reduce(v)
    assert [p - q for p, q in zip(v, rest)] in M and M.reduce(rest) == rest
    both = M & N
    assert M.contains(both) and N.contains(both) and [x, 2 * y, z] in both
    assert (M + N).contains(M) and (M + N).contains(N) and M + N == N + M
    square = Submodule(R, [x, y, 0], [0, y, z], [z, 0, x])   # its annihilator divides a power of the determinant
    top = x * y * x + y * z * z
    ann = square.annihilator()
    assert ann == R.ideal(top) and square.fitting_ideal() == R.ideal(top)
    for g in ann.generators:
        assert all([g if i == j else 0 for i in range(3)] in square for j in range(3))
    # as ideals
    I, J = R.ideal(x ** 2, y * z), R.ideal(x * y, z ** 2)
    meet = Submodule(R, *[[g] for g in I.generators]) & Submodule(R, *[[g] for g in J.generators])
    assert R.ideal(*[v[0] for v in meet.generators]) == I & J
    assert Submodule(R, [1, 0], [x, 1]).is_everything() and Submodule(R, rank=2).is_zero()
    raises(ValueError, lambda: Submodule(R, [x], [x, y]))
    raises(ValueError, lambda: Submodule(R))
    raises(TypeError, lambda: Submodule(PolynomialRing(ZZ, "x", "y"), [1]))


def test_syzygies():
    for _ in range(4):
        elements = [some(R) for _ in range(3)]
        found = syzygies(*elements)
        for v in found.generators:
            assert not dot(v, elements)
        f, g, h = elements
        assert [g, -f, 0] in found and [0, h, -g] in found
    vectors = [[x, y], [y, z], [z, x], [x + y, 1]]
    found = syzygies(*vectors)
    assert found.rank == 4 and found.generators
    for v in found.generators:
        assert not any(dot(v, [w[i] for w in vectors]) for i in range(2))
    assert syzygies(x, x).generators in ([[1, -1]], [[-1, 1]])


def test_relations():
    s, t = PolynomialRing(QQ, "s", "t").variables
    I = algebraic_relations(s ** 3, s ** 2 * t, s * t ** 2, t ** 3, names="a b c d")
    assert I == S.ideal(a * c - b ** 2, b * d - c ** 2, a * d - b * c)
    assert algebraic_relations(s + t, s * t).is_zero()
    # symmetric polynomials: the square of the product of the differences is made of the others
    e = [x + y + z, x * y + y * z + z * x, x * y * z, (x - y) * (y - z) * (z - x)]
    I = algebraic_relations(*e, names="p q r w")
    p, q, r, w = I.ring.variables
    assert I == I.ring.ideal(w ** 2 - (p ** 2 * q ** 2 - 4 * q ** 3 - 4 * p ** 3 * r + 18 * p * q * r - 27 * r ** 2))


# -- resolutions and Hilbert series --

def exact(F):
    """Each matrix must generate exactly the relations between the columns of the one before."""
    for M, N in zip(F.matrices, list(F.matrices[1:]) + [None]):
        columns = [[row[j] for row in M] for j in range(len(M[0]))]
        relations = syzygies(*columns)
        if N is None:
            assert relations.is_zero()
        else:
            assert relations == Submodule(F.ring, *[[row[j] for row in N] for j in range(len(N[0]))])


def test_resolutions():
    ideals = [S.ideal(a * c - b ** 2, b * d - c ** 2, a * d - b * c), S.ideal(a, b, c, d), S.ideal(a ** 2, a * b, b ** 3), S.ideal(a * b, b * c, c * d, d * a),
              S.ideal(a * d - b * c, a ** 2 * c - b ** 3, c ** 3 - b * d ** 2, a * c ** 2 - b ** 2 * d), S.ideal(a ** 2 + b ** 2 + c ** 2, a * b * c - d ** 3)]
    ranks = [[1, 3, 2], [1, 4, 6, 4, 1], [1, 3, 2], [1, 4, 4, 1], [1, 4, 4, 1], [1, 2, 1]]
    for I, sizes in zip(ideals, ranks):
        F = I.free_resolution()
        assert F.ranks == sizes, F
        exact(F)
        assert F.hilbert_series() == I.hilbert_series()
        assert not any(f and not f.degree() for M in F.matrices for row in M for f in row)
    assert [I.free_resolution().is_cohen_macaulay() for I in ideals] == [True, True, True, False, False, True]
    assert ideals[1].free_resolution().regularity() == 0 and ideals[4].free_resolution().regularity() == 2
    exact(R.ideal(x ** 2 - y, x * y - z, z ** 2 + x).free_resolution())
    M = Submodule(R, [x, y ** 2], [y, x * z], degrees=[1, 0])
    F = free_resolution(M)
    exact(F)
    assert F.hilbert_series() == M.hilbert_series()
    raises(ValueError, lambda: free_resolution(Submodule(R, [x, y ** 2])))
    raises(ValueError, lambda: R.ideal(x ** 2 - y, y * z).free_resolution().regularity())


def test_hilbert_series():
    for I in (S.ideal(a * b, c ** 2 * d, a ** 3), S.ideal(a * c - b ** 2, b * d - c ** 2, a * d - b * c), S.ideal(a ** 2 - b * c, d ** 3), S.ideal(a, b)):
        H, leads = I.hilbert_series(), [g.value[0][0] for g in I.groebner_basis("grevlex")]
        for k in range(8):
            count = sum(sum(m) == k and not any(all(i <= j for i, j in zip(n, m)) for n in leads) for m in product(range(k + 1), repeat=4))
            assert H[k] == count
        assert H.polynomial()(20) == H[20] and H.dimension == I.dimension()
    # a smooth plane curve of degree n has (n - 1)(n - 2)/2 holes
    for n in range(1, 7):
        H = R.ideal(x ** n + y ** n + z ** n).hilbert_series()
        assert H.degree == n and H.arithmetic_genus() == (n - 1) * (n - 2) // 2
    assert S.ideal(a ** 2 + b * c, a * d - b ** 2 + c ** 2).hilbert_series().arithmetic_genus() == 1
    # points
    assert R.ideal(x ** 2 - 1, y ** 3 - x, z - y).degree() == 6
    H = R.ideal(1).hilbert_series()
    assert H.dimension == -1 and H[0] == 0
    assert repr(R.ideal(R(0)).hilbert_series()) == "1/(1 - t)**3"


# -- decomposition --

def decomposed(I, primes=None, smallest=None):
    """The parts must have this intersection, and be primary."""
    parts, over = I.primary_decomposition(), I.associated_primes()
    both = I.ring.ideal(1)
    for Q, P in zip(parts, over):
        both = both & Q
        assert P.contains(Q) and P.is_prime() and Q.is_primary() and P.is_radical()
        for g in P.generators:
            assert any(g ** k in Q for k in range(1, 12))
    assert both == I
    for k in range(len(parts)):                              # none can be left out
        rest = I.ring.ideal(1)
        for j, Q in enumerate(parts):
            rest = rest if j == k else rest & Q
        assert rest != I
    least = I.minimal_primes()
    assert all(any(P == Q for Q in over) for P in least)
    assert len(least) == sum(not any(P != Q and P.contains(Q) for Q in over) for P in over)
    rad = I.ring.ideal(1)
    for P in least:
        rad = rad & P
    assert I.radical() == rad and I.is_radical() == (rad == I)
    assert primes is None or len(over) == primes
    assert smallest is None or len(least) == smallest


def test_decomposition():
    decomposed(R.ideal(x ** 2, x * y), 2, 1)
    decomposed(R.ideal(x * z - y ** 2, x ** 3 - y * z), 2, 2)
    decomposed(R.ideal(x * y, y * z, z * x), 3, 3)
    decomposed(R.ideal(x ** 2 * y, y ** 2 * z, z ** 2 * x), 4, 3)
    decomposed(R.ideal(x ** 2 - 2, y ** 2 - 8, z ** 3), 2, 2)
    decomposed(R.ideal(x ** 2 - 2, y ** 2 - 3), 1, 1)
    decomposed(R.ideal(x * (x ** 2 + y ** 2 - 1), y * (x ** 2 + y ** 2 - 1) ** 2), 4, 2)
    decomposed(R.ideal((x - 1) * (y - 2) * z, (x - 1) * (y + z), z ** 2 * (x - y)), 4, 4)
    decomposed(S.ideal(a * b + b * c + c * d + d * a, a + b + c + d, a * b * c + b * c * d + c * d * a + d * a * b, a * b * c * d - 1), 8, 2)
    decomposed(S.ideal(a ** 2, b ** 2, a * c + b * d), 2, 1)
    decomposed(R.ideal(x ** 3 * (y - z) ** 2), 2, 2)
    for p in (2, 7):
        u, v = PolynomialRing(GF(p), "u", "v").variables
        decomposed(Ideal(u.ring, u ** p - u, v ** 2 - u))
        decomposed(Ideal(u.ring, u ** 2 + u + 1, v ** 2 + v + 1))


def test_random_decompositions():
    for _ in range(4):
        decomposed(R.ideal(some(R, 1) * some(R), some(R, 1) * some(R, 1)))


def test_prime_and_maximal():
    assert R.ideal(x, y).is_prime() and not R.ideal(x, y).is_maximal()
    assert R.ideal(x - 1, y, z ** 2 - 2).is_maximal() and not R.ideal(x - 1, y, z ** 2 - 4).is_prime()
    assert R.ideal(R(0)).is_prime() and not R.ideal(1).is_prime()
    assert R.ideal(x ** 2, x * y, y ** 2).is_primary() and not R.ideal(x ** 2, x * y).is_primary()
    assert QuotientRing(R, [x ** 2 + 1, y, z]).is_field() and QuotientRing(R, [x * y - z]).is_integral_domain()
    # x -> (x, y) for all of GF(4)^2: many points for few combinations of the variables
    for field in (GF(2), GF(3), GF(4)):
        u, v = PolynomialRing(field, "u", "v").variables
        n = field.order()
        decomposed(Ideal(u.ring, u ** n - u, v ** n - v), n * n, n * n)
    assert repr(Ideal(ZZ, 360).primary_decomposition()) == "[(8), (9), (5)]" and Ideal(ZZ, 360).radical() == Ideal(ZZ, 30)
    assert Ideal(ZZ, 360).saturation(6) == Ideal(ZZ, 5)
    assert R.ideal(x ** 2 * y, x * z).saturation(x) == R.ideal(y, z)
    assert R.ideal(x * z, y * z).saturation(R.ideal(x, y)) == R.ideal(z)


def test_local():
    # a node, a cusp and a line that touches with 3 points at once
    assert R.ideal(y ** 2 - x ** 3 - x ** 2, x - y, z).multiplicity(0, 0, 0) == 3
    assert R.ideal(y ** 2 - x ** 3, x, z).multiplicity(0, 0, 0) == 2
    f, g = x ** 2 + y ** 2 - 1, (x - 1) * (x + y - 1)
    I = R.ideal(f, g, z)
    assert (I.multiplicity(1, 0, 0), I.multiplicity(0, 1, 0), I.multiplicity(2, 0, 0)) == (3, 1, 0) and I.degree() == 4
    raises(ValueError, lambda: R.ideal(x * y, z).multiplicity(0, 0, 0))
    assert R.ideal(x ** 2 + y ** 2 - z ** 2).singular_locus().radical() == R.ideal(x, y, z)
    assert R.ideal(x ** 2 + y ** 2 + z ** 2 - 1).singular_locus().is_everything()
    # two cylinders touch in 2 points
    assert R.ideal(x ** 2 + z ** 2 - 1, y ** 2 + z ** 2 - 1).singular_locus().radical() == R.ideal(x, y, z ** 2 - 1)


# -- fractions --

def test_localization():
    odd = Localization(ZZ, 2)
    assert odd(4) / 6 == odd(2) / 3 and odd(QQ("3/5")).denominator() == 5
    raises(ZeroDivisionError, lambda: odd(1) / 2)
    assert Localization(ZZ, powers_of=6)(5) / 12 * 12 == 5
    raises(ZeroDivisionError, lambda: Localization(ZZ, powers_of=6)(1) / 5)
    raises(ValueError, lambda: Localization(ZZ, 6))
    raises(TypeError, lambda: Localization(ZZ))
    A = Localization(R, R.ideal(x, y))
    for _ in range(5):
        f, g, h = some(R), some(R) * x + 1, some(R) * y + z
        u, v = A(f) / g, A(h) / g
        assert u + v == A(f + h) / g and u * v == A(f * h) / g ** 2 and (u - u) == 0
        assert v.is_unit() and v * v.inverse() == 1
    assert not A(x).is_unit() and A(z).is_unit() and A.is_local() and not A.is_field()
    L = Localization(R, x)
    assert (L(x ** 3 * y) / (y + z)).valuation() == 3
    assert L(x ** 3 * y).factor()[1] == [(L(x), 3)]


def test_rational_functions():
    K = FractionField(S)
    A, B, C, D = K.variables
    M = MatrixRing(K, 2)([[A, B], [C, D]])
    assert M * M.inverse() == 1 and M.det() == A * D - B * C
    assert ((A / B).derivative("b")) == -A / B ** 2 and (A / B)(6, 3, 0, 0) == 2
    P = PolynomialRing(K, "t")
    t = P.variables[0]
    f = (t ** 2 - A) * (t - B / C) ** 2 * (A * t + 1)
    unit, parts = f.factor()
    assert unit * prod(g ** k for g, k in parts) == f and sorted(k for _, k in parts) == [1, 1, 2]
    assert (t ** 2 - A).is_irreducible() and not (t ** 2 - A ** 2).is_irreducible()
    K = FractionField(PolynomialRing(GF(5), "u"))
    u = K.variables[0]
    assert (1 / u + 1 / (u + 1)).denominator() == u.numerator() * (u + 1).numerator() and u ** -2 * u ** 2 == 1
    t = PolynomialRing(K, "t").variables[0]
    assert len(((t ** 2 - u ** 2) * (t ** 3 - u)).factor()[1]) == 3
    assert FractionField(ZZ) == QQ


def test_method_examples():
    method_examples(Ideal)
    for cls in (Submodule, FreeResolution, HilbertSeries, Localization):
        method_examples(cls)


if __name__ == "__main__":
    run(globals())
