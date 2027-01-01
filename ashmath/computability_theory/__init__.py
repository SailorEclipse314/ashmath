"""Computability: Turing machines of many kinds and busy beavers, lambda calculi, processes that talk to each other, recursive functions, register machines, and
questions that no program can always answer."""

from .turing import TuringMachine
from .several_tapes import MultitapeTuringMachine, OracleTuringMachine
from .branching_machines import NondeterministicTuringMachine, ProbabilisticTuringMachine
from .quantum_machines import QuantumTuringMachine
from .busy_beavers import busy_beaver, busy_beaver_search
from .lambda_calculus import LambdaTerm
from .lambda_mu import LambdaMuTerm
from .pi_calculus import PiProcess
from .recursive import RecursiveFunction
from .registers import RegisterMachine, fractran
from .numbering import cantor_pair, cantor_unpair, decode_list, encode_list
from .correspondence import post_correspondence

__all__ = ["TuringMachine", "MultitapeTuringMachine", "OracleTuringMachine", "NondeterministicTuringMachine",
           "ProbabilisticTuringMachine", "QuantumTuringMachine", "busy_beaver", "busy_beaver_search", "LambdaTerm", "LambdaMuTerm", "PiProcess", "RecursiveFunction", "RegisterMachine",
           "fractran", "cantor_pair", "cantor_unpair", "encode_list", "decode_list", "post_correspondence"]
