"""Lie theory: matrices for the representations of Lie algebras, products of exponentials, kinds of Lie algebras, branching, and pictures of roots."""

from .weight_representations import highest_weight_representation, LieRepresentation
from .exponentials import baker_campbell_hausdorff, expm_derivative
from .kinds import classify_lie_algebra, compact_form
from .branching import Branching, branching_rule
from .coxeter_planes import coxeter_plane

__all__ = ["LieRepresentation", "highest_weight_representation",
           "baker_campbell_hausdorff", "expm_derivative",
           "classify_lie_algebra", "compact_form",
           "Branching", "branching_rule",
           "coxeter_plane"]
