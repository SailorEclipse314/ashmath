"""Proofs: theories with axioms such as those of groups, whole numbers and ZFC or your own, theorems with proofs that
are checked step by step or found by ashmath, assumed theorems, what rests on what, and rewriting systems."""

from .script import ProofError
from .rewriting import RewriteSystem
from .theories import Theorem, Theory

__all__ = ["Theory", "Theorem", "ProofError", "RewriteSystem"]
