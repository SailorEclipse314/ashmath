"""Ordinals and cardinals: arithmetic past infinity, epsilon numbers, infinite sizes, Goodstein's sequences, hydras,
and hierarchies of functions."""

from .ordinals import Ordinal, omega, veblen
from .cardinals import Cardinal
from .hierarchies import hardy, slow_growing
from .goodstein import goodstein_end, goodstein_sequence
from .hydras import Hydra

__all__ = ["Ordinal", "omega", "veblen", "Cardinal", "hardy", "slow_growing", "goodstein_sequence",
           "goodstein_end", "Hydra"]
