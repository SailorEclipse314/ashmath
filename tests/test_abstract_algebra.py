"""Tests for abstract_algebra: groups, rings, fields, Galois theory, Lie algebras
and the Cayley-Dickson construction."""

from random import Random

from checks import close, raises, run

from ashmath import (
    abelian_group, abelian_group_from_relations, alternating_group, bicomplex, CayleyDickson,
    chinese_remainder, class_number, commutator, coset_table, cosh, cyclic_group,
    cyclotomic_polynomial, CyclotomicField, dicyclic_group, dihedral_group, direct_product,
    discrete_log, dual_complex, dual_number, exp, factor, fundamental_unit, galois_group,
    general_linear_group, GF, gl, Group, heisenberg_algebra, heisenberg_group,
    hermite_normal_form, HypercomplexSystem, IntegersMod, is_solvable_by_radicals, jacobi_symbol,
    klein_four_group, legendre_symbol, LieAlgebra, mathieu_group, Matrix, MatrixRing,
    minimal_polynomial, multiplicative_order, Num, NumberField, NumberSystem, octonion,
    partitions, Permutation, PermutationGroup, pi, PolynomialRing, presented_group,
    primitive_root, ProductRing, projective_special_linear_group, QQ, QuadraticField,
    QuadraticIntegers, quaternion, quaternion_group, QuotientRing, robinson_schensted, RootSystem,
    rotation_quaternion, rubiks_cube_group, sedenion, semidirect_product, simple_lie_algebra,
    sinh, sl, slerp, smith_normal_form, so, sp, specht_dimension, special_linear_group,
    split_complex, split_octonion, split_quaternion, splitting_field, sqrt_mod, standard_tableaux,
    su, symmetric_character, symmetric_group, units_group, upper_triangular_algebra, Vector, xgcd,
    ZZ)


def text(x):
    return str(x).replace(" ", "")


def names(groups):
    return [G.describe() for G in groups]


def multiply(factors, start):
    for f, k in factors:
        start = start * f ** k
    return start


class Python:
    """Use the Python version of the C++ functions for a while."""

    def __enter__(self):
        from ashmath.abstract_algebra import factoring, groups, many_variables, presentations
        from ashmath.core import integers
        self.kept = [(m, m._native) for m in
                     (factoring, groups, many_variables, presentations, integers)]
        for m, _ in self.kept:
            m._native = None

    def __exit__(self, *problem):
        for m, native in self.kept:
            m._native = native


# Whole numbers modulo n

def test_modular():
    assert xgcd(240, 46) == (2, -9, 47)
    assert chinese_remainder([2, 3, 2], [3, 5, 7]) == (23, 105)
    assert chinese_remainder([1, 3], [4, 6]) == (9, 12)
    raises(ValueError, chinese_remainder, [1, 2], [4, 6])
    assert multiplicative_order(2, 7) == 3 and multiplicative_order(10, 97) == 96
    assert primitive_root(10 ** 9 + 7) == 5
    p = 10 ** 9 + 9
    assert sqrt_mod(5, p) ** 2 % p == 5
    assert pow(3, discrete_log(13, 3, 17), 17) == 13
    k = discrete_log(123456, 5, 10 ** 9 + 7)
    assert pow(5, k, 10 ** 9 + 7) == 123456
    for q in (3, 5, 7, 11, 13):
        squares = {x * x % q for x in range(1, q)}
        for x in range(q):
            right = 0 if x == 0 else 1 if x in squares else -1
            assert legendre_symbol(x, q) == jacobi_symbol(x, q) == right
    assert jacobi_symbol(2, 15) == 1


def test_large_gcd():
    from ashmath.core.integers import _gcd
    x = 7
    for bits in (350, 420, 640, 3000):
        for less in (0, 1, 64, 200):
            x = pow(3, x % 1000 + bits, 2 ** bits - 1)
            y = pow(5, x % 1000 + bits, 2 ** (bits - less) - 1)
            for a, b in ((x, y), (x * y, x * (y + 1)), (2 ** bits, 2 ** (bits - less)),
                         (-x * 12, y * 18), (x, x), (x, 0), (2 ** bits - 1, 2 ** bits)):
                fast = _gcd(a, b)
                with Python():
                    assert abs(fast) == abs(_gcd(a, b))


# Rings and polynomials

def test_integers_mod():
    R = IntegersMod(12)
    assert R(5) ** -1 == 5 and R(7) + 8 == 3
    assert [int(u) for u in R.units()] == [1, 5, 7, 11]
    assert [int(x) for x in R.nilpotents()] == [0, 6]
    assert [int(x) for x in R.idempotents()] == [0, 1, 4, 9]
    assert len(R.ideals()) == 6
    assert not R.is_field() and IntegersMod(13).is_field()
    raises(ZeroDivisionError, R(4).inverse)


def test_ring_rules():
    x = PolynomialRing(GF(3), "x").x
    for R in (IntegersMod(6), GF(4), GF(9), MatrixRing(GF(2), 2), QuotientRing(x.ring, x ** 2 - 1),
              ProductRing(GF(2), IntegersMod(4))):
        some = R.elements()[:12]
        assert len(R.elements()) == R.order()
        for a in some:
            assert a + 0 == a and a * 1 == a and 1 * a == a and a - a == 0
            assert a.is_unit() == (a in R.units())
            if a.is_unit():
                assert a * a.inverse() == 1
            for b in some:
                assert a + b == b + a
                if R.is_commutative():
                    assert a * b == b * a
                for c in some[:5]:
                    assert (a * b) * c == a * (b * c)
                    assert a * (b + c) == a * b + a * c


def test_matrix_rings():
    A = MatrixRing(IntegersMod(6), 2)([[1, 2], [3, 5]])
    assert A * A.inverse() == 1
    B = MatrixRing(QQ, 3)([[1, 2, 3], [0, 1, 4], [5, 6, 0]])
    assert text(B.inverse()) == "[[-24,18,5],[20,-15,-4],[-5,4,1]]"
    assert text(MatrixRing(ZZ, 2)([[1, 2], [3, 4]]).charpoly()) == "x**2-5*x-2"
    raises(ZeroDivisionError, MatrixRing(ZZ, 2)([[1, 2], [3, 4]]).inverse)


def test_polynomials():
    x = PolynomialRing(QQ, "x").x
    q, r = divmod(x ** 5 + 1, 2 * x ** 2 + 3)
    assert q * (2 * x ** 2 + 3) + r == x ** 5 + 1 and r.degree() < 2
    assert text(6 * x ** 3 - x / 2 + QQ(1, 3)) == "6*x**3-1/2*x+1/3"
    assert (x ** 3 - 2).discriminant() == -108
    assert (x ** 2 - 1).gcd(x ** 3 - 1) == x - 1
    assert (x ** 2 - 1).resultant(x - 3) == 8
    g, s, t = xgcd(x ** 2 + 1, x - 1)
    assert g == 1 and s * (x ** 2 + 1) + t * (x - 1) == 1
    assert (x ** 2 + 1)(3) == 10
    close((x ** 2 + 1)(Num("0.5")), Num("1.25"))
    assert (x ** 2 + 1)(Matrix([[0, 1], [-1, 0]])) == Matrix([[0, 0], [0, 0]])
    y = PolynomialRing(ZZ, "y").y
    assert QQ(1, 3) < QQ(1, 2) <= 1 and abs(ZZ(-3)) == 3 and not ZZ(2) > 2
    raises(TypeError, lambda: GF(5)(1) < GF(5)(2))
    assert (4 * y ** 2 - 4).gcd(6 * y - 6) == 2 * y - 2
    raises(ZeroDivisionError, divmod, x, 0 * x)


def test_factor():
    x = PolynomialRing(QQ, "x").x
    assert text(factor(lambda x: x ** 12 - 1)) == (
        "(1,[(x-1,1),(x+1,1),(x**2+1,1),(x**2-x+1,1),(x**2+x+1,1),(x**4-x**2+1,1)])")
    assert (x ** 4 - 10 * x ** 2 + 1).is_irreducible()          # but not modulo any prime
    assert (2 * x + 6).factor() == (2, [(x + 3, 1)])
    P = 3 * (x - 1) ** 3 * (x ** 2 + 2) ** 2 * (2 * x + 1)
    c, parts = P.factor()
    assert multiply(parts, c) == P and [k for _, k in parts] == [1, 3, 2]
    assert cyclotomic_polynomial(105)[7] == -2
    big = (x ** 16 + 7 * x ** 5 - 3) * (x ** 15 - 2 * x ** 7 + 2)
    assert [f.degree() for f, _ in big.factor()[1]] == [15, 16]
    assert text(factor(lambda x: x ** 4 + 1, GF(5))) == "(1,[(x**2+2,1),(x**2+3,1)])"
    assert len(factor(lambda x: x ** 4 - 4, QuadraticField(2))[1]) == 3
    y = PolynomialRing(GF(4), "y").y
    c, parts = (y ** 8 + y ** 4 + 1).factor()
    assert [(f.degree(), k) for f, k in parts] == [(1, 4), (1, 4)]
    assert multiply(parts, c) == y ** 8 + y ** 4 + 1


def test_factor_in_both_languages():
    for p in (2, 3, 101, 10 ** 9 + 7, 2 ** 61 - 1):
        x = PolynomialRing(GF(p), "x").x
        for P in (x ** 12 - 1, (x ** 5 + x + 1) ** 3 * (x ** 2 + 1), x ** 9 + x ** 4 + 5 * x + 1,
                  x ** 6 + x ** 3 + x):
            fast = P.factor()
            with Python():
                assert fast == P.factor()
            assert multiply(fast[1], fast[0]) == P
            assert all(f.is_irreducible() for f, _ in fast[1])


def test_groebner():
    S = PolynomialRing(QQ, "x", "y")
    x, y = S.variables
    I = S.ideal(x ** 2 + y ** 2 - 1, x - y)
    assert text(I.groebner_basis()) == "[y**2-1/2,x-y]"
    assert I.dimension() == 0 and len(I.monomial_basis()) == 2
    assert x ** 2 - y ** 2 in I and x not in I
    assert S.ideal(x * y) & S.ideal(x ** 2) == S.ideal(x ** 2 * y)
    assert S.ideal(x ** 2 * y).quotient(S.ideal(x)) == S.ideal(x * y)
    assert S.ideal(x ** 2).radical_contains(x) and x not in S.ideal(x ** 2)
    assert (x ** 2 - y ** 2).gcd(x ** 2 + 2 * x * y + y ** 2) == x + y
    # the curve (t**2, t**3) is y**2 = x**3
    T = PolynomialRing(QQ, "t", "x", "y")
    t, x, y = T.variables
    assert T.ideal(x - t ** 2, y - t ** 3).eliminate("t") == T.ideal(y ** 2 - x ** 3)


def test_groebner_in_both_languages():
    for base in (QQ, GF(101)):
        for order in ("lex", "grevlex"):
            S = PolynomialRing(base, "a", "b", "c", "d", order=order)
            a, b, c, d = S.variables
            cyclic = [a + b + c + d, a * b + b * c + c * d + d * a,
                      a * b * c + b * c * d + c * d * a + d * a * b, a * b * c * d - 1]
            other = [a ** 2 / 3 - b * c + 2, b ** 2 - 5 * a * d, c ** 2 + a - d, d ** 2 - b / 7]
            for P in (cyclic, other):
                fast = S.ideal(*P).groebner_basis()
                with Python():
                    assert fast == S.ideal(*P).groebner_basis()
                assert all(p in S.ideal(*fast) for p in P)


def test_quotient_rings():
    S = PolynomialRing(QQ, "x", "y")
    x, y = S.variables
    R = QuotientRing(S, x ** 2 - 2, y ** 2 - 3)
    assert R(x + y).inverse() == R(y - x)
    Q = QuotientRing(PolynomialRing(GF(2), "x"), lambda x: x ** 2 + 1)
    assert Q.order() == 4 and not Q.is_field() and len(Q.ideals()) == 3
    assert QuotientRing(PolynomialRing(GF(2), "x"), lambda x: x ** 2 + x + 1).is_field()
    Z = QuadraticIntegers(-1)
    assert QuotientRing(Z, 3 + Z.generator).order() == 10 and QuotientRing(Z, 3).is_field()


# Fields

def test_finite_fields():
    F = GF(9)
    a = F.generator
    assert a.order() == 8 and len(set(F.elements())) == 9
    assert all(x ** 9 == x for x in F.elements())
    assert (a ** 2).sqrt() ** 2 == a ** 2 and (a ** 5).log() == 5
    raises(ValueError, a.sqrt)
    assert a.minimal_polynomial()(a) == 0
    assert (a + 1).inverse() * (a + 1) == 1
    F = GF(2 ** 40)
    assert F.generator ** (2 ** 40 - 1) == 1
    b = F.generator ** 5 + 1
    assert b * b.inverse() == 1
    assert GF(7).count_irreducible(2) == len(GF(7).irreducible_polynomials(2)) == 21
    small, large = GF(9), GF(81)
    assert large(small.generator) ** 8 == 1
    raises(ValueError, GF, 12)


def test_number_fields():
    K = NumberField(lambda x: x ** 3 - 2)
    b = K.generator
    assert b ** 3 == 2 and (1 + b) * (1 / (1 + b)) == 1
    assert (1 + b).norm() == 3 and (1 + b).trace() == 3
    assert text((1 + b).minimal_polynomial()) == "x**3-3*x**2+3*x-3"
    assert K.signature() == (1, 1) and K.discriminant() == -108 and not K.is_galois()
    raises(ValueError, NumberField, lambda x: x ** 2 - 1)
    assert CyclotomicField(5).galois_group().describe() == "C4"
    assert CyclotomicField(8).galois_group().describe() == "C2 x C2"
    r = QuadraticField(5).generator
    assert minimal_polynomial((1 + r) / 2)((1 + r) / 2) == 0


def test_splitting_fields():
    K, roots = splitting_field(lambda x: x ** 3 - 2)
    assert K.degree == 6 and [r ** 3 for r in roots] == [2, 2, 2] and len(set(roots)) == 3
    assert K.galois_group().describe() == "S3"
    K, roots = splitting_field(lambda x: x ** 4 - 2)
    assert K.degree == 8 and all(r ** 4 == 2 for r in roots) and sum(roots) == 0
    K, roots = splitting_field(lambda x: (x ** 2 - 2) * (x ** 2 - 3) * (x - 1) ** 2)
    assert K.degree == 4 and len(roots) == 6
    K, roots = splitting_field(lambda x: x ** 3 + x + 1, GF(2))
    assert K.order() == 8 and all(r ** 3 + r + 1 == 0 for r in roots)
    a = GF(4).generator
    K, roots = splitting_field(lambda x: x ** 3 - a, GF(4))
    assert K.order() == 64 and len(set(roots)) == 3 and all(r ** 9 == 1 for r in roots)


def test_quadratic_integers():
    Z = QuadraticIntegers(-1)
    i = Z.generator
    c, parts = Z(5).factor()
    assert multiply(parts, c) == 5 and len(parts) == 2
    assert (7 + i).gcd(5).norm() == 5 and len(Z.units()) == 4
    q, r = divmod(27 - 23 * i, 8 + i)
    assert q * (8 + i) + r == 27 - 23 * i and r.norm() < 65
    assert [class_number(d) for d in (-1, -5, -23, -163, -47, 10, 79, 82, 229)] == [
        1, 2, 3, 1, 5, 2, 3, 4, 3]
    for d in (2, 3, 5, 13, 61, 94):
        assert abs(fundamental_unit(d).norm()) == 1
    assert text(fundamental_unit(2)) == "1+sqrt(2)"


def test_integer_matrices():
    A = Matrix([[2, 4, 4], [-6, 6, 12], [10, 4, 16]])
    D, U, V = smith_normal_form(A, True)
    assert D == Matrix([[2, 0, 0], [0, 2, 0], [0, 0, 156]]) and U * A * V == D
    H, U = hermite_normal_form(A, True)
    assert U * A == H and smith_normal_form(U) == Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert abelian_group_from_relations([[2, 4, 4], [0, 6, 0]]) == (1, [2, 6])


# Groups

def test_permutations():
    a, b = Permutation((1, 2, 3)), Permutation((1, 2))
    assert a * b == Permutation((1, 3)) and (a * b)(1) == a(b(1))
    assert a.order() == 3 and a.sign() == 1 and b.sign() == -1
    assert a * a.inverse() == Permutation() and a ** -2 == a
    assert Permutation((1, 2), (3, 4, 5)).cycle_type() == (3, 2)


def test_named_groups():
    assert names((
        symmetric_group(4), alternating_group(5), dihedral_group(4), quaternion_group(),
        dicyclic_group(3), projective_special_linear_group(2, 7),
        semidirect_product(cyclic_group(7), cyclic_group(3), [lambda x: x ** 2]))) == [
        "S4", "A5", "D4", "Q8", "Dic3", "PSL(2, 7)", "C7 : C3"]
    assert names(units_group(n) for n in (8, 15, 24)) == ["C2 x C2", "C2 x C4", "C2 x C2 x C2"]
    assert [mathieu_group(n).order() for n in (11, 12, 22, 23, 24)] == [
        7920, 95040, 443520, 10200960, 244823040]
    assert rubiks_cube_group().order() == 43252003274489856000
    assert general_linear_group(2, 3).order() == 48 and heisenberg_group(3).order() == 27
    assert symmetric_group(20).order() == 2432902008176640000
    assert direct_product(cyclic_group(2), cyclic_group(3)).is_cyclic()
    assert abelian_group(4, 6).abelian_invariants() == [2, 12]


def test_subgroups():
    assert [len(symmetric_group(n).subgroups()) for n in (3, 4)] == [6, 30]
    G = symmetric_group(4)
    assert [N.order() for N in G.normal_subgroups()] == [1, 4, 12, 24]
    assert [H.order() for H in G.derived_series()] == [24, 12, 4, 1]
    assert G.composition_factors() == ["C2", "C3", "C2", "C2"]
    assert (G / klein_four_group()).describe() == "S3"
    assert [len(G.sylow_subgroups(p)) for p in (2, 3)] == [3, 4]
    assert G.is_solvable() and not G.is_nilpotent() and alternating_group(5).is_simple()
    D = dihedral_group(8)
    assert D.nilpotency_class() == 3 and D.center().order() == 2
    assert D.frattini_subgroup().order() == 4
    assert sorted(symmetric_group(5).class_equation()) == [1, 10, 15, 20, 20, 24, 30]
    for H in G.subgroups(conjugate=False):
        sides = G.cosets(H)
        assert len(sides) == G.index(H) and G.normalizer(H).is_normal(H)
        assert G.is_normal(H) == (G.normalizer(H).order() == 24)
    raises(ValueError, G.quotient, G.sylow_subgroup(2))


def test_subgroups_in_both_languages():
    def masks(G):
        return [[H.order(), sorted(map(str, H.elements()))] for H in G.subgroups()]
    for make in (lambda: symmetric_group(4), lambda: dihedral_group(12), quaternion_group,
                 lambda: abelian_group(2, 2, 4), lambda: special_linear_group(2, 3)):
        fast = masks(make())
        with Python():
            assert fast == masks(make())


def test_homomorphisms():
    S3, S4 = symmetric_group(3), symmetric_group(4)
    assert len(S3.homomorphisms(S4)) == 34
    f = S4.quotient_map(klein_four_group())
    assert f.kernel().order() == 4 and f.is_surjective() and not f.is_injective()
    a, b = S4.elements()[5], S4.elements()[17]
    assert f(a) * f(b) == f(a * b)
    assert S4.automorphism_group().describe() == "S4"
    assert quaternion_group().automorphism_group().describe() == "S4"
    assert abelian_group(2, 2, 2).automorphism_group().order() == 168
    assert not dihedral_group(4).is_isomorphic(quaternion_group())
    iso = dihedral_group(3).isomorphism(S3)
    assert iso.is_isomorphism() and (iso.inverse() * iso)(dihedral_group(3).elements()[4]) == (
        dihedral_group(3).elements()[4])


def test_group_tables():
    G = Group.from_table([[0, 1, 2], [1, 2, 0], [2, 0, 1]])
    assert G.describe() == "C3"
    raises(ValueError, Group.from_table, [[0, 1, 2], [1, 0, 2], [2, 2, 0]])


def test_permutation_groups():
    G = symmetric_group(4)
    assert G.stabilizer(1).order() == 6 and G.is_primitive() and not dihedral_group(4).is_primitive()
    assert dihedral_group(6).count_colorings(2) == 13            # necklaces that can be turned over
    P = PermutationGroup(Permutation((1, 2, 3)), Permutation((4, 5)))
    assert P.orbits() == [[1, 2, 3], [4, 5]] and P.order() == 6
    assert Permutation((1, 2)) not in P and Permutation((1, 3, 2), (4, 5)) in P


def test_presentations():
    assert names((
        presented_group(lambda a, b: [a ** 4, b ** 2, (a * b) ** 2]),
        presented_group(lambda x, y: [x ** 2, y ** 3, (x * y) ** 5]))) == ["D4", "A5"]
    assert presented_group(lambda a, b, c, d, e: [
        (a * b, c), (b * c, d), (c * d, e), (d * e, a), (e * a, b)]).order() == 11
    raises(ValueError, presented_group, lambda a, b: [a ** 2], most=2000)

    def relations(a, b):
        return [a ** 2, b ** 3, (a * b) ** 7, commutator(a, b) ** 4]
    assert presented_group(relations).order() == 168
    fast = coset_table(relations, lambda a, b: b)
    assert len(next(iter(fast.values()))) == 56
    with Python():
        assert fast == coset_table(relations, lambda a, b: b)


def test_characters():
    for G, degrees in ((symmetric_group(4), [1, 1, 2, 3, 3]), (quaternion_group(), [1, 1, 1, 1, 2]),
                       (alternating_group(5), [1, 3, 3, 4, 5]),
                       (special_linear_group(2, 3), [1, 1, 1, 2, 2, 2, 3])):
        T = G.character_table()
        assert T.degrees() == degrees
        assert all(a.inner(b) == (1 if i == j else 0)
                   for i, a in enumerate(T) for j, b in enumerate(T))
        assert [int(k) for k in T.regular().decompose()] == degrees
    T = quaternion_group().character_table()
    assert T[4].indicator() == -1
    values = sorted(alternating_group(5).character_table()[1].values)
    close([values[1], values[-1]], [(1 - Num(5).sqrt()) / 2, 3])
    assert mathieu_group(11).character_table().degrees() == [1, 10, 10, 10, 11, 16, 16, 44, 45, 55]


def test_galois_groups():
    assert names(map(galois_group, (
        lambda x: x ** 4 - 2, lambda x: x ** 5 - x - 1, lambda x: x ** 5 + 20 * x + 16,
        lambda x: x ** 5 - 5 * x + 12, lambda x: x ** 4 + 1, lambda x: x ** 3 - 3 * x + 1,
        lambda x: x ** 4 + x + 1, lambda x: x ** 4 + 8 * x + 12, lambda x: x ** 6 - 2))) == [
        "D4", "S5", "A5", "D5", "C2 x C2", "C3", "S4", "A4", "D6"]
    assert is_solvable_by_radicals(lambda x: x ** 5 - 2)
    assert not is_solvable_by_radicals(lambda x: x ** 5 - x - 1)


def test_partitions():
    assert partitions(4) == [(4,), (3, 1), (2, 2), (2, 1, 1), (1, 1, 1, 1)]
    assert len(standard_tableaux((3, 2))) == specht_dimension((3, 2)) == 5
    assert sum(specht_dimension(p) ** 2 for p in partitions(7)) == 5040
    assert symmetric_character((2, 1), (3,)) == -1
    assert robinson_schensted([3, 1, 2]) == ([[1, 2], [3]], [[1, 3], [2]])
    degrees = sorted(specht_dimension(p) for p in partitions(5))
    assert degrees == symmetric_group(5).character_table().degrees()


# The Cayley-Dickson construction

def test_quaternions():
    i, j, k = (CayleyDickson.unit(n, 4) for n in (1, 2, 3))
    assert i * j == k and j * i == -k and i * i == -1 and i * j * k == -1
    q = quaternion(1, 2, 3, 4)
    assert q.norm() == 30 and q.conjugate() == quaternion(1, -2, -3, -4)
    close(list(q * q.inverse()), [1, 0, 0, 0])
    close(list(q.sqrt() ** 2), [1, 2, 3, 4])
    close(list(q.ln().exp()), [1, 2, 3, 4])
    turn = rotation_quaternion([0, 0, 1], pi() / 2)
    close(turn.rotate([1, 0, 0]), Vector(0, 1, 0))
    close(turn.rotation_matrix(), Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 1]]))
    half = slerp(quaternion(1), turn, Num("0.5"))
    close(list(half), list(rotation_quaternion([0, 0, 1], pi() / 4)))
    p = quaternion(2, -1, 5, 3)
    assert p.left_matrix() * q.left_matrix() == (p * q).left_matrix()


def test_octonions_and_sedenions():
    e = [CayleyDickson.unit(n, 8) for n in range(8)]
    assert e[1].associator(e[2], e[4]) == 2 * e[7]
    a, b = octonion(1, 2, 3, 4, 5, 6, 7, 8), octonion(3, -1, 4, 1, -5, 9, 2, 6)
    assert (a * b).norm() == a.norm() * b.norm()                   # not true of sedenions
    assert (a * a) * b == a * (a * b)
    assert len(CayleyDickson.zero_divisors()) == 168
    x, y = CayleyDickson.zero_divisors()[0]
    assert x and y and x * y == 0
    assert sedenion(1, 2) * sedenion(1, 2).inverse() == 1
    assert CayleyDickson([1, 2], squares=[1]) * CayleyDickson([1, -2], squares=[1]) == -3


# Lie algebras

def test_lie_algebras():
    L = sl(2)
    e, f, h = L.basis()
    assert e.bracket(f) == h and h.bracket(e) == 2 * e and h.bracket(f) == -2 * f
    assert L.killing_form() == Matrix([[0, 4, 0], [4, 0, 0], [0, 0, 8]])
    assert len(L.derivations()) == 3
    close(L.casimir([x.matrix() for x in L.basis()]), Matrix([["0.375", 0], [0, "0.375"]]))
    assert [(A.dimension, A.is_semisimple(), A.rank()) for A in (
        sl(3), so(4), so(5), sp(4), su(3))] == [
        (8, True, 2), (6, True, 2), (10, True, 2), (10, True, 2), (8, True, 2)]
    G = gl(3)
    assert G.center().dimension == G.radical().dimension == 1
    assert G.quotient(G.center()).is_semisimple()
    raises(ValueError, G.quotient, gl(3).center())
    U = upper_triangular_algebra(3)
    assert U.is_solvable() and not U.is_nilpotent()
    assert upper_triangular_algebra(4, strict=True).is_nilpotent()
    assert heisenberg_algebra().center().dimension == 1
    assert LieAlgebra(3, {(0, 1): [0, 0, 1]}).is_nilpotent()
    raises(ValueError, LieAlgebra, 3, {(0, 1): [0, 0, 1], (0, 2): [1, 0, 0], (1, 2): [0, 1, 0]})
    A, B = Matrix([[1, 2], [3, 4]]), Matrix([[0, 1], [5, 2]])
    assert commutator(A, B) == A * B - B * A


def test_simple_lie_algebras():
    for name, dimension in (("A3", 15), ("B3", 21), ("C3", 21), ("D4", 28), ("G2", 14)):
        L = simple_lie_algebra(name)
        assert L.dimension == RootSystem(name).dimension() == dimension
        assert L.is_semisimple() and L.rank() == int(name[1:])
        x, y, z = (L(list(range(k, k + dimension))) for k in (1, -7, 4))
        assert not (x.bracket(y.bracket(z)) + y.bracket(z.bracket(x)) + z.bracket(x.bracket(y)))
    assert simple_lie_algebra("E8").dimension == 248


def test_root_systems():
    assert [RootSystem(n).weyl_order() for n in ("G2", "F4", "E6", "E7", "E8")] == [
        12, 1152, 51840, 2903040, 696729600]
    assert RootSystem("F4").weyl_group().order() == 1152
    assert RootSystem("E6").exponents() == [1, 4, 5, 7, 8, 11]
    A2, G2 = RootSystem("A2"), RootSystem("G2")
    assert A2.tensor_product((1, 1), (1, 1)) == {
        (3, 0): 1, (2, 2): 1, (1, 1): 2, (0, 3): 1, (0, 0): 1}
    assert G2.representation_dimension(1, 0) == 7 and sum(G2.weights(1, 1).values()) == 64
    assert RootSystem("E8").representation_dimension(0, 0, 0, 0, 0, 0, 0, 1) == 248
    assert not G2.is_simply_laced() and len(G2.roots()) == 12
    raises(ValueError, RootSystem, "E9")



# ---------------------------------------------------------------------------
# Your own number systems
# ---------------------------------------------------------------------------

def laws_the_slow_way(A, M):
    """The laws about three elements, by trying all triples."""
    every = [(a, b, c) for a in range(len(A)) for b in range(len(A)) for c in range(len(A))]
    return {
        "+ associative": all(A[A[a][b]][c] == A[a][A[b][c]] for a, b, c in every),
        "* associative": all(M[M[a][b]][c] == M[a][M[b][c]] for a, b, c in every),
        "left distributive": all(M[a][A[b][c]] == A[M[a][b]][M[a][c]] for a, b, c in every),
        "right distributive": all(M[A[a][b]][c] == A[M[a][c]][M[b][c]] for a, b, c in every)}


def test_laws_of_random_systems():
    chance = Random(3)
    broken_by = {
        "+ associative": lambda a, b, c: (a + b) + c != a + (b + c),
        "* associative": lambda a, b, c: (a * b) * c != a * (b * c),
        "left distributive": lambda a, b, c: a * (b + c) != a * b + a * c,
        "right distributive": lambda a, b, c: (a + b) * c != a * c + b * c}
    seen = set()
    for t in range(3000):
        n = chance.choice([1, 2, 2, 3, 4])
        A, M = ([[chance.randrange(n) for _ in range(n)] for _ in range(n)] for _ in "+*")
        if t % 2:
            A = [[(i + j) % n for j in range(n)] for i in range(n)]
        if t % 3 == 0:
            M = [[i * j * chance.choice([1, 1, 1, 0]) % n for j in range(n)] for i in range(n)]
        laws, right = NumberSystem(A, M).laws(), laws_the_slow_way(A, M)
        assert {name: laws[name].holds for name in right} == right, (A, M)
        seen.add(tuple(right.values()))
        for name, broken in broken_by.items():
            assert right[name] or broken(*laws[name].example)
    assert len(seen) > 8


def test_kinds_of_systems():
    def kind(add, multiply, elements):
        return NumberSystem(add, multiply, elements).describe()

    def plus(a, b):
        return a + b

    def times(a, b):
        return a * b

    def modulo(n):
        return lambda a, b: (a + b) % n, lambda a, b: a * b % n, range(n)
    assert [kind(*modulo(n)) for n in (1, 2, 6, 7)] == [
        "commutative ring", "field", "commutative ring", "field"]
    assert kind(lambda a, b: (a + b) % 8, lambda a, b: a * b % 8, [0, 2, 4, 6]) \
        == "commutative ring without 1"
    assert kind(plus, times, MatrixRing(GF(2), 2).elements()) == "ring"
    assert kind(plus, times, GF(9).elements()) == "field"
    assert kind(max, min, "abcd") == "commutative semiring"
    assert kind(min, lambda a, b: a, range(3)) == "neither a ring nor a semiring"
    cross = NumberSystem(lambda a, b: tuple((x + y) % 3 for x, y in zip(a, b)),
                         lambda a, b: tuple((a[i - 2] * b[i - 1] - a[i - 1] * b[i - 2]) % 3
                                            for i in range(3)),
                         [(x, y, z) for x in range(3) for y in range(3) for z in range(3)])
    assert cross.describe() == "nonassociative ring"
    assert cross.counterexample(lambda a, b: a * b == -(b * a)) is None
    assert cross.counterexample(
        lambda a, b, c: a*(b*c) + b*(c*a) + c*(a*b) == cross.zero) is None


def test_own_field():
    F = GF(4).elements()
    S = NumberSystem([[F.index(a + b) for b in F] for a in F],
                     [[F.index(a * b) for b in F] for a in F], name="F4")
    assert S.describe() == "field" and str(S) == "F4" and len(S) == S.order() == 4
    for a in S:
        for b in S:
            assert (a - b) + b == a and (not b != S.zero or a / b * b == a)
        for n in range(1, 12):
            power = a
            for _ in range(n - 1):
                power = power * a
            assert a**n == power and (a == 0 or a**-n * power == 1)
    raises(ZeroDivisionError, S.zero.inverse)
    assert S(2) + 3 == 3 + S(2) == 1 and S(2) in S and 5 not in S and S(2) != 3
    R = S.ring()
    assert R.is_field() and R.is_commutative() and R.characteristic() == 2 and R(5) == R.one
    assert R.unit_group().describe() == "C3" and R(S(2)).order() == 3 and len(R.ideals()) == 2
    P = PolynomialRing(R, "x")
    f = P.variables[0]**4 + P.variables[0]
    assert len(f.factor()[1]) == 4 and multiply(f.factor()[1], f.factor()[0]) == f
    A = MatrixRing(R, 2)([[S(2), 1], [1, 1]])
    assert A * A**-1 == 1


def test_systems_from_samples():
    whole = NumberSystem(lambda a, b: a + b, lambda a, b: a * b)
    laws = whole.laws()
    assert whole.describe() == "seems to be an integral domain" and not whole.is_finite()
    assert {law.holds for law in laws.values()} == {None} and laws["inverses"].verdict == "none found"
    assert whole.zero == 0 and whole.one == 1 and whole(7) * 100 == 700 and whole(3)**5 == 243
    raises(ZeroDivisionError, whole(3).inverse)
    raises(ValueError, whole.elements)
    assert whole.ring().characteristic() == 0
    units = [CayleyDickson.unit(i, 8) for i in range(8)]
    O = NumberSystem(lambda a, b: a + b, lambda a, b: a * b, samples=[octonion(0)] + units,
                     negative=lambda a: -a, inverse=lambda a: a.inverse())
    assert O.describe() == "seems to be a nonassociative ring"
    a, b, c = O.laws()["* associative"].example
    assert (a * b) * c != a * (b * c) and O.laws()["inverses"].holds is None
    # the rounded average, with and without your own idea of equal
    third = [Num(1) / 3, Num(1) / 7, Num(2) / 3, Num(1) / 11]
    options = dict(samples=third, contains=lambda a: 0 < a < 1)
    S = NumberSystem(lambda a, b: (a + b) / 2, lambda a, b: a * b, **options)
    assert S.laws()["* associative"].holds is False and S.laws()["* closed"].holds is None
    S = NumberSystem(lambda a, b: (a + b) / 2, lambda a, b: a * b, **options,
                     equal=lambda a, b: abs(a - b) < Num("1e-40"))
    assert S.laws()["* associative"].holds is None and S.laws()["+ associative"].holds is False
    raises(ValueError, S, 2)


def test_bad_systems():
    S = NumberSystem(lambda a, b: a + b, lambda a, b: a * b, range(4))
    assert S.laws()["+ closed"].example == (1, 3) and S.laws()["+ associative"].holds
    raises(ValueError, lambda: S(2) + 3)
    raises(ValueError, S.ring)
    raises(ValueError, S.counterexample, "nonsense")
    raises(ValueError, lambda: -S(1))
    raises(ValueError, S, 9)
    raises(TypeError, lambda: S(1) + NumberSystem(max, min, range(4))(1))
    raises(ValueError, NumberSystem, max, min, [])
    raises(ValueError, NumberSystem, max, min, [1, 1])
    raises(ValueError, NumberSystem, [[0, 1]], max, range(2))
    raises(ValueError, NumberSystem, [[0]], max)
    raises(TypeError, NumberSystem, max, min, [[1], [2]])
    raises(TypeError, NumberSystem, max, 3, range(2))
    raises(TypeError, NumberSystem, max, min, range(2), one=1)
    raises(ValueError, NumberSystem(max, min, range(301)).laws)
    raises(ValueError, lambda: NumberSystem(lambda a, b: a, lambda a, b: a, range(2)).one)



# ---------------------------------------------------------------------------
# Hypercomplex numbers
# ---------------------------------------------------------------------------

def test_hypercomplex_products():
    chance = Random(5)

    def some(n):
        return [chance.randrange(-9, 10) for _ in range(n)]
    for _ in range(40):
        for make, squares in ((split_complex, [1]), (dual_number, [0]), (dual_complex, [-1, 0]),
                              (split_quaternion, [-1, 1]), (split_octonion, [-1, -1, 1])):
            n = 2 ** len(squares)
            a, b = some(n), some(n)
            right = CayleyDickson(a, squares) * CayleyDickson(b, squares)
            assert (make(*a) * make(*b)).parts == right.parts
            assert make(*a).norm() == CayleyDickson(a, squares).norm()
        a, b = some(4), some(4)
        z, w, u, v = Num(*a[:2]), Num(*a[2:]), Num(*b[:2]), Num(*b[2:])
        first, second = z * u, z * v + w * u                      # (z + w e)(u + v e)
        assert (dual_complex(*a, commutative=True) * dual_complex(*b, commutative=True)).parts == (
            first.real, first.imag, second.real, second.imag)
        # a bicomplex number is a pair of complex ones: put j = i and j = -i
        x, y = bicomplex(*a), bicomplex(*b)
        for s in (1, -1):
            def value(t):
                return Num(t[0] - s * t[3], t[1] + s * t[2])
            assert value(x * y) == value(x) * value(y)


def test_hypercomplex_arithmetic():
    kinds = [split_complex(3, 1), dual_number(3, 1), dual_complex(3, 1, 2, -1), bicomplex(3, 1, 1, 0),
             dual_complex(3, 1, 2, -1, commutative=True), split_quaternion(4, 1, 2, 1)]
    for x in kinds + [split_octonion(5, 1, 0, 2, 1, 0, 0, 1)]:
        close(list((x * x.inverse()).parts), [1] + [0] * (len(x) - 1), 40)
        assert x + 1 - x == 1 and 2 * x == x + x and x**3 == (x * x) * x and x**0 == 1
        assert x != 3 and -x + x == 0 and hash(x - x + 2) == hash(Num(2))
    for x in kinds:
        close(list(x.ln().exp().parts), list(x.parts), 40)
        close(list((x.sqrt() * x.sqrt()).parts), list(x.parts), 40)
        close(list((x**0.5).parts), list(x.sqrt().parts), 40)
    close(list(dual_number(2, 3).exp().parts), [exp(2), 3 * exp(2)])
    close(list(split_complex(0, 2).exp().parts), [cosh(2), sinh(2)])
    for x in (split_complex(1, 1), dual_number(0, 3), bicomplex(1, 0, 0, 1), split_octonion(1, 0, 0, 0, 1)):
        assert x.is_zero_divisor()
        raises(ZeroDivisionError, x.inverse)
    assert not split_complex(2, 1).is_zero_divisor() and not split_complex(0).is_zero_divisor()
    raises(ValueError, split_complex(1, 2).ln)
    raises(ValueError, split_octonion(1, 2).exp)
    raises(ValueError, bicomplex(1, 2, 3, 4).norm)
    raises(ValueError, lambda: split_complex(1, 2) + dual_number(1, 2))
    raises(TypeError, lambda: split_complex(1, 2) + Num(0, 1))
    raises(ValueError, split_complex, Num(0, 1))
    raises(ValueError, split_octonion, *range(9))
    assert split_complex(1, 2) != dual_number(1, 2)


def test_own_units():
    S = HypercomplexSystem(["i", "j", "k"], {
        ("i", "i"): -1, ("j", "j"): -1, ("k", "k"): -1, ("i", "j"): "k", ("j", "i"): "-k",
        ("j", "k"): "i", ("k", "j"): "- i", ("k", "i"): "j", ("i", "k"): {"j": -1}})
    a, b = (1, 2, 3, 4), (5, -6, 7, 8)
    assert (S(*a) * S(*b)).parts == (quaternion(*a) * quaternion(*b)).parts
    assert S.is_associative() and not S.is_commutative() and S.dimension == 4
    assert repr(S(0, -1, 2)) == "-i + 2j" and repr(S.multiplication_table()[1]) == "[i, -1, k, -j]"
    assert not split_octonion(1).system.is_associative() and bicomplex(1).system.is_commutative()
    assert S == HypercomplexSystem("i,j,k", {(u, v): dict(zip([1, "i", "j", "k"], (x * y).parts))
                                             for u, x in zip("ijk", S.basis())
                                             for v, y in zip("ijk", S.basis())})
    for units, products in [("", {}), ("j j", {}), ("j", {}), ("2", {("2", "2"): 1}),
                            ("j", {("j", "j"): "k"}), ("j", {("j", "j"): 1, ("j", "k"): 1}),
                            ("j", {("j", "j"): Num(0, 1)})]:
        raises(ValueError, HypercomplexSystem, units, products)


if __name__ == "__main__":
    run(globals())
