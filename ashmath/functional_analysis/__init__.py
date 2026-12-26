"""Functional analysis: normed spaces and Hilbert spaces, their duals, inequalities, and a library of theorems."""

from .spaces import InnerProductSpace, NormedSpace
from .sequence_spaces import SequenceSpace
from .function_spaces import (
    BoundedVariation, ContinuousFunctions, HolderSpace, LebesgueSpace, LorentzSpace, OrliczSpace, SchwartzSpace,
    SobolevSpace)
from .analytic_spaces import BergmanSpace, FockSpace, HardySpace, KernelFunction, ReproducingKernelSpace
from .finite_dimensions import (
    extreme_points, FiniteNormedSpace, hahn_banach_extension, minkowski_functional, separating_hyperplane)
from .solving import fixed_point, Frame, lax_milgram
from .inequalities import norm_inequality, NormInequality
from .theorems import analysis_theorem, analysis_theorems, AnalysisTheorem

__all__ = ["NormedSpace", "InnerProductSpace",
           "SequenceSpace",
           "LebesgueSpace", "ContinuousFunctions", "HolderSpace", "SobolevSpace", "BoundedVariation",
           "LorentzSpace", "OrliczSpace", "SchwartzSpace",
           "HardySpace", "BergmanSpace", "FockSpace", "ReproducingKernelSpace", "KernelFunction",
           "FiniteNormedSpace", "hahn_banach_extension", "minkowski_functional", "separating_hyperplane",
           "extreme_points",
           "fixed_point", "lax_milgram", "Frame",
           "norm_inequality", "NormInequality",
           "analysis_theorem", "analysis_theorems", "AnalysisTheorem"]
