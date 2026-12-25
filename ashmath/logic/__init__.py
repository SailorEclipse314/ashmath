"""Logic and sets: statements that are true or false, truth tables and a solver, and finite sets, relations and partial orders."""

from .solver import solve_clauses
from .propositions import Proposition, TruthTable
from .sets import cartesian_product, set_partitions, subsets
from .relations import Relation
from .orders import Poset

__all__ = ["Proposition", "TruthTable", "solve_clauses", "subsets", "set_partitions", "cartesian_product",
           "Relation", "Poset"]
