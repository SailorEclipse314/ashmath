"""Spectral theory: the spectral theorem, functions of matrices, pseudospectra, Jacobi operators and spectra with bands."""

from .matrices import (
    functional_calculus, gershgorin_disks, joint_spectrum, lanczos, perturbation_series, Pseudospectrum,
    pseudospectrum, rayleigh_quotient, resolvent, resolvent_norm, riesz_projection, spectral_decomposition,
    spectral_distance, SpectralDecomposition)
from .jacobi_operators import JacobiOperator, orthogonal_polynomials, stieltjes_inversion
from .bands import band_spectrum, functional_determinant, heat_trace, hill_bands, hill_discriminant

__all__ = ["spectral_decomposition", "SpectralDecomposition", "functional_calculus", "resolvent", "resolvent_norm",
           "Pseudospectrum", "pseudospectrum", "riesz_projection", "gershgorin_disks", "rayleigh_quotient",
           "joint_spectrum", "perturbation_series", "spectral_distance", "lanczos",
           "JacobiOperator", "orthogonal_polynomials", "stieltjes_inversion",
           "band_spectrum", "hill_discriminant", "hill_bands", "heat_trace", "functional_determinant"]
