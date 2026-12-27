"""Other logics: what must be and what is known, proofs that are programs, more values than true and false, and things that are
used up."""

from .modal import ModalFormula
from .intuitionistic import IntuitionisticFormula
from .kripke import KripkeModel
from .many_valued import ManyValuedLogic
from .linear import LinearSequent

__all__ = ["ModalFormula", "KripkeModel", "IntuitionisticFormula", "ManyValuedLogic", "LinearSequent"]
