"""Logic: statements that are true or false, their truth tables, and a solver that finds out when they are true."""

from .solver import solve_clauses
from .propositions import Proposition, TruthTable

__all__ = ["Proposition", "TruthTable", "solve_clauses"]
