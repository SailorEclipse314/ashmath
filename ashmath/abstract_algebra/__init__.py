"""Groups, rings, fields, Galois theory, Lie algebras, hypercomplex numbers and your own
number systems."""

from .modular import (
    chinese_remainder, discrete_log, jacobi_symbol, legendre_symbol, multiplicative_order,
    primitive_root, sqrt_mod, xgcd)
from .rings import IntegersMod, MatrixRing, ProductRing, QQ, Ring, RingElement, ZZ
from .polynomial_rings import cyclotomic_polynomial, factor, PolynomialRing
from .ideals import Ideal, QuotientRing
from .fields import (
    CyclotomicField, GF, minimal_polynomial, NumberField, QuadraticField, splitting_field)
from .quadratic import class_number, fundamental_unit, QuadraticIntegers
from .integer_matrices import abelian_group_from_relations, hermite_normal_form, smith_normal_form
from .permutations import Permutation
from .groups import Group, Homomorphism
from .permutation_groups import PermutationGroup
from .named_groups import (
    abelian_group, alternating_group, cyclic_group, dicyclic_group, dihedral_group,
    direct_product, general_linear_group, heisenberg_group, klein_four_group, mathieu_group,
    projective_special_linear_group, quaternion_group, rubiks_cube_group, semidirect_product,
    special_linear_group, symmetric_group, units_group)
from .presentations import coset_table, presented_group
from .characters import Character, CharacterTable
from .galois import galois_group, is_solvable_by_radicals
from .young import (
    robinson_schensted, specht_dimension, standard_tableaux, symmetric_character)
from .cayley_dickson import (
    CayleyDickson, octonion, quaternion, quaternion_from_matrix, rotation_quaternion, sedenion,
    slerp)
from .hypercomplex import (
    bicomplex, dual_complex, dual_number, Hypercomplex, HypercomplexSystem, split_complex,
    split_octonion, split_quaternion)
from .number_systems import NumberSystem
from .quaternion_matrices import QuaternionMatrix
from .dual_quaternions import DualQuaternion, rigid_motion, sclerp, screw_motion
from .root_systems import RootSystem
from .lie_algebras import (
    commutator, gl, heisenberg_algebra, LieAlgebra, simple_lie_algebra, sl, so, sp, su,
    upper_triangular_algebra)

__all__ = ["xgcd", "chinese_remainder", "multiplicative_order", "primitive_root", "discrete_log",
           "legendre_symbol", "jacobi_symbol", "sqrt_mod", "Ring", "RingElement", "ZZ", "QQ",
           "IntegersMod", "MatrixRing", "ProductRing", "PolynomialRing", "factor",
           "cyclotomic_polynomial", "Ideal", "QuotientRing", "GF", "NumberField",
           "QuadraticField", "CyclotomicField", "splitting_field", "minimal_polynomial",
           "QuadraticIntegers", "fundamental_unit", "class_number", "smith_normal_form",
           "hermite_normal_form", "abelian_group_from_relations", "Permutation", "Group",
           "Homomorphism", "PermutationGroup", "symmetric_group", "alternating_group",
           "cyclic_group", "dihedral_group", "dicyclic_group", "quaternion_group",
           "klein_four_group", "abelian_group", "units_group", "general_linear_group",
           "special_linear_group", "projective_special_linear_group", "heisenberg_group",
           "mathieu_group", "direct_product", "semidirect_product", "rubiks_cube_group",
           "presented_group", "coset_table", "Character", "CharacterTable", "galois_group",
           "is_solvable_by_radicals", "standard_tableaux", "specht_dimension",
           "symmetric_character", "robinson_schensted", "CayleyDickson", "quaternion", "octonion",
           "sedenion", "rotation_quaternion", "quaternion_from_matrix", "slerp", "NumberSystem",
           "HypercomplexSystem", "Hypercomplex", "split_complex", "dual_number", "dual_complex",
           "bicomplex", "split_quaternion", "split_octonion",
           "QuaternionMatrix", "DualQuaternion", "rigid_motion", "screw_motion", "sclerp",
           "RootSystem", "LieAlgebra", "commutator", "gl", "sl", "so", "sp", "su", "heisenberg_algebra",
           "upper_triangular_algebra", "simple_lie_algebra"]
