"""Proofs: theories with axioms such as those of groups, whole numbers and ZFC or your own, theorems with proofs that
are checked step by step, assumed theorems, and what rests on what."""

from .script import ProofError
from .theories import Theorem, Theory

__all__ = ["Theory", "Theorem", "ProofError"]
