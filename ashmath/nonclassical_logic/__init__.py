"""Other logics: what must be and what is known, proofs that are programs, more values than true and false, things that are
used up, and contradictions that don't prove everything."""

from .modal import ModalFormula
from .intuitionistic import IntuitionisticFormula
from .kripke import KripkeModel
from .many_valued import ManyValuedLogic
from .linear import LinearSequent
from .proof_trees import ProofTree
from .paraconsistent import ParaconsistentLogic
from .relevant import RelevantFormula, RoutleyMeyerModel

__all__ = ["ModalFormula", "KripkeModel", "IntuitionisticFormula", "ManyValuedLogic", "LinearSequent", "ParaconsistentLogic",
           "RelevantFormula", "RoutleyMeyerModel", "ProofTree"]
