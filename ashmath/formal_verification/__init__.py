"""Formal verification: what always or sometimes happens in a system with states (model checking, CTL and LTL), and proofs that a
program does what it says (Hoare logic), with loop invariants that ashmath finds itself."""

from .temporal import TemporalFormula
from .transition_systems import Trace, TransitionSystem
from .programs import Program
from .verifying import Verification

__all__ = ["TemporalFormula", "TransitionSystem", "Trace", "Program", "Verification"]
