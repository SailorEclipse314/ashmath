"""Logic and sets: statements that are true or false, truth tables and a solver, "for all" and "there exists",
models, conditions about numbers, the axioms of set theory, and finite sets, relations and partial orders."""

from .solver import solve_clauses
from .propositions import Proposition, TruthTable
from .sets import cartesian_product, set_partitions, subsets
from .relations import Relation
from .orders import Poset
from .first_order import FirstOrderFormula
from .structures import Structure
from .models import all_models, find_model
from .dense_orders import eliminate_quantifiers
from .conditions import solve_conditions
from .arithmetic import decide_arithmetic
from .set_theory import PureSet, von_neumann_universe, zfc_axiom, zfc_axioms

__all__ = ["Proposition", "TruthTable", "solve_clauses", "subsets", "set_partitions", "cartesian_product",
           "Relation", "Poset", "FirstOrderFormula", "Structure", "find_model",
           "all_models", "eliminate_quantifiers", "solve_conditions", "decide_arithmetic", "zfc_axiom", "zfc_axioms", "PureSet", "von_neumann_universe"]
