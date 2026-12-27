"""Computability: Turing machines and busy beavers, lambda calculus, recursive functions, register machines, and
questions that no program can always answer."""

from .turing import TuringMachine
from .busy_beavers import busy_beaver, busy_beaver_search
from .lambda_calculus import LambdaTerm
from .recursive import RecursiveFunction
from .registers import RegisterMachine, fractran
from .numbering import cantor_pair, cantor_unpair, decode_list, encode_list
from .correspondence import post_correspondence

__all__ = ["TuringMachine", "busy_beaver", "busy_beaver_search", "LambdaTerm", "RecursiveFunction", "RegisterMachine",
           "fractran", "cantor_pair", "cantor_unpair", "encode_list", "decode_list", "post_correspondence"]
