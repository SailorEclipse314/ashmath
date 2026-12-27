"""Statistics, probability distributions, random samples, tests and regression."""

from .descriptive import (
    correlation, covariance, kurtosis, mean, median, mode, quantile, skewness,
    standard_deviation, variance)
from .distributions import (
    beta_cdf, beta_pdf, beta_quantile, binomial_cdf, binomial_pmf, binomial_quantile,
    chi_square_cdf, chi_square_pdf, chi_square_quantile, exponential_cdf, exponential_pdf,
    exponential_quantile, f_cdf, f_pdf, f_quantile, gamma_cdf, gamma_pdf, gamma_quantile,
    normal_cdf, normal_pdf, normal_quantile, poisson_cdf, poisson_pmf, poisson_quantile,
    t_cdf, t_pdf, t_quantile, uniform_cdf, uniform_pdf, uniform_quantile)
from .samples import (
    beta_sample, binomial_sample, chi_square_sample, exponential_sample, f_sample,
    gamma_sample, normal_sample, poisson_sample, random_sample, set_seed, t_sample,
    uniform_sample)
from .hypothesis import (
    adjust_p_values, anova, binomial_test, chi_square_test, correlation_test, fisher_exact_test,
    t_test, variance_test)
from .rank_tests import (
    kolmogorov_smirnov_test, kruskal_wallis_test, mann_whitney_test, permutation_test, wilcoxon_test)
from .regression import linear_regression, LinearRegression

__all__ = ["mean", "median", "mode", "quantile", "variance", "standard_deviation",
           "covariance", "correlation", "skewness", "kurtosis",
           "normal_pdf", "normal_cdf", "normal_quantile",
           "gamma_pdf", "gamma_cdf", "gamma_quantile", "beta_pdf", "beta_cdf",
           "beta_quantile", "t_pdf", "t_cdf", "t_quantile",
           "chi_square_pdf", "chi_square_cdf", "chi_square_quantile",
           "f_pdf", "f_cdf", "f_quantile",
           "exponential_pdf", "exponential_cdf", "exponential_quantile",
           "uniform_pdf", "uniform_cdf", "uniform_quantile",
           "binomial_pmf", "binomial_cdf", "binomial_quantile",
           "poisson_pmf", "poisson_cdf", "poisson_quantile",
           "set_seed", "random_sample", "normal_sample", "gamma_sample", "beta_sample",
           "t_sample", "chi_square_sample", "f_sample", "exponential_sample",
           "uniform_sample", "binomial_sample", "poisson_sample",
           "t_test", "chi_square_test", "variance_test", "anova", "correlation_test",
           "binomial_test", "fisher_exact_test", "adjust_p_values", "mann_whitney_test",
           "wilcoxon_test", "kruskal_wallis_test", "kolmogorov_smirnov_test",
           "permutation_test", "linear_regression", "LinearRegression"]
