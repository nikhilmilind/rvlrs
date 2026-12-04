import contextlib
import copy
import io
import unittest
import warnings
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import scipy as sp

import rvlrs.covariates as cov
from rvlrs import HMCOptions, ScoreEB, ScoreRVLRS, ScoreSumStats
from rvlrs.util import (
    log_mid_p_value,
    log_p_value,
    log_poisson_binomial_pmf,
    pb_pivot_ci
)

from .score_fixtures import (
    FAST_EB_OPTIONS,
    MAX_MAC,
    TEST_DATA_DIR,
    ScoreTestCase,
    confidence_interval_reference,
    exact_p_value_reference,
    feasibility_eb,
    mid_p_value_reference,
    remove_simulation,
    simulate_sum_stats,
    x_chromosome_eb
)

OUTPUT_PREFIX = TEST_DATA_DIR / Path('score_rvlrs/test_simulation')

# The interval bounds are found by bisection in util.b_pivot_ci and util.pb_pivot_ci,
# which stops at a relative and absolute tolerance of 1E-3, so a bound is only that
# accurate. The tests allow twice that.
CI_RTOL = 2E-3
CI_ATOL = 2E-3

# The simulation and the summary statistics derived from it are shared by every class in
# this module, since building them is the expensive part and none of the tests mutate them
SUM_STATS = None


def setUpModule():

    global SUM_STATS

    SUM_STATS = simulate_sum_stats(OUTPUT_PREFIX)


def tearDownModule():

    # Remove simulated genotypes and phenotypes from disk
    remove_simulation(OUTPUT_PREFIX)


# Two studies that share G2 and G3, with G1 only in the first and G4 only in the second.
# The values are chosen so that the inverse-variance-weighted estimates order the genes as
# G4, G2, G3, G1, which is neither alphabetical nor the order of either study on its own.
STUDY_1 = {
    'marker': np.array(['G1', 'G2', 'G3']),
    'chrom': np.array(['1', '2', 'X']),
    'beta_hat': np.array([0.5, -1.0, 2.0]),
    'se_hat': np.array([1.0, 0.5, 1.0]),
    'R': np.array([10, 20, 30]),
    'n': 1_000,
    'A': np.array([1, 2, 3]),
    'eta_bar_hat': np.array([-0.1, -0.2, -0.3])
}
STUDY_2 = {
    'marker': np.array(['G2', 'G3', 'G4']),
    'chrom': np.array(['2', 'X', '22']),
    'beta_hat': np.array([1.0, -0.4, -0.2]),
    'se_hat': np.array([0.5, 0.5, 2.0]),
    'R': np.array([40, 50, 60]),
    'n': 2_000,
    'A': np.array([4, 5, 6]),
    'eta_bar_hat': np.array([0.4, 0.5, 0.6])
}

# Worked by hand from the two studies above, in the sorted order
SORTED_MARKER = np.array(['G4', 'G2', 'G3', 'G1'])
SORTED_CHROM = np.array(['22', '2', 'X', '1'])
BETA_HAT_IVW = np.array([-0.2, 0.0, 0.08, 0.5])
SE_HAT_IVW = np.array([2.0, 1 / np.sqrt(8), 1 / np.sqrt(5), 1.0])
MASK = np.array([
    [0, 1, 1, 1],
    [1, 1, 1, 0]
])

PER_STUDY_ATTRS = ('beta_hat', 'se_hat', 'eta_bar_hat', 'V', 'S', 'R', 'A')


def fitted_study(study):

    # ScoreRVLRS takes studies whose EB prior has been fit, and the simple prior only
    # needs the global parameters, which are set by hand here rather than estimated
    sum_stats = ScoreSumStats(**study, verbose=False)
    sum_stats.omega_hat = 0.1
    sum_stats.sigma2_eta_hat = 0.5

    eb = ScoreEB(sum_stats)
    eb.fit_simple_eb(verbose=False)

    return eb


class TestScoreRVLRS(ScoreTestCase):

    r'''The zeroth-order likelihood of a single study, and the inference that comes with it.

    A single study keeps the order of its summary statistics, so the arrays of
    `self.sum_stats` line up with the rows of every curve here.
    '''

    @classmethod
    def setUpClass(cls):

        eb, _ = cls.fitted_globals(SUM_STATS)
        cls.sum_stats = eb.sum_stats
        cls.rvlrs = cls.single_study_rvlrs(cls.sum_stats)

    def test_init_single_study_keeps_the_order_of_the_summary_statistics(self):

        self.assertTrue(np.array_equal(self.rvlrs.marker, self.sum_stats.marker), msg='A single study should keep the order of its summary statistics')
        self.assertTrue(np.array_equal(np.asarray(self.rvlrs.A[0]), np.asarray(self.sum_stats.A)), msg='The contingency counts are not aligned with the summary statistics')

    def test_init_requires_the_contingency_counts(self):

        # The prior can be fit without the local parameters, so the constructor is what
        # has to refuse them
        eb, _ = self.fitted_globals(self.sum_stats)
        eb.fit_simple_eb(verbose=False)

        with self.assertRaises(RuntimeError, msg='Building the likelihood before the local parameters should raise'):
            ScoreRVLRS(eb, verbose=False)

    def test_zero_order_likelihood_does_not_depend_on_the_global_parameters(self):

        # The global parameters only reach the prior, and a prior is required to build the
        # likelihood, so two very different ones have to give identical curves
        beta_grid = jnp.linspace(-5, 5, 11)

        curves = []
        for omega_hat, sigma2_eta_hat in [(0.05, 0.1), (0.4, 3.0)]:
            sum_stats = self.unfitted_copy(self.sum_stats)
            sum_stats.omega_hat = jnp.asarray(omega_hat)
            sum_stats.sigma2_eta_hat = jnp.asarray(sigma2_eta_hat)
            curves.append(np.asarray(self.single_study_rvlrs(sum_stats).log_likelihood_zero(beta_grid)))

        self.assertTrue(np.array_equal(curves[0], curves[1]), msg='The zeroth-order likelihood should not depend on the global parameters')
        self.assertTrue(np.allclose(curves[0], np.asarray(self.rvlrs.log_likelihood_zero(beta_grid))), msg='The zeroth-order likelihood should not depend on the global parameters')

    def test_log_likelihood_zero_matches_the_closed_form(self):

        beta_grid = np.linspace(-3, 3, 31)
        log_likelihood = np.asarray(self.rvlrs.log_likelihood_zero(jnp.asarray(beta_grid)))

        A = np.asarray(self.sum_stats.A)[:, None]
        R = np.asarray(self.sum_stats.R)[:, None]
        eta_bar_hat = np.asarray(self.sum_stats.eta_bar_hat)[:, None]
        expected = A * beta_grid[None, :] - R * np.logaddexp(0, beta_grid[None, :] + eta_bar_hat)

        self.assertTrue(np.allclose(log_likelihood, expected), msg='The zeroth-order likelihood of one study is not its closed form')

    def test_log_likelihood_zero(self):

        beta_grid = jnp.linspace(-5, 5, 101)
        log_likelihood = self.rvlrs.log_likelihood_zero(beta_grid)

        self.assertEqual(log_likelihood.shape, (self.sum_stats.m, len(beta_grid)), msg='The log-likelihood has the wrong dimensions')
        self.assertFalse(jnp.isinf(log_likelihood).any(), msg='Infinite values in the log-likelihood are unexpected')
        self.assertFalse(jnp.isnan(log_likelihood).any(), msg='NaN values in the log-likelihood are unexpected')

    def test_log_likelihood_zero_at_a_single_point(self):

        log_likelihood = self.rvlrs.log_likelihood_zero(jnp.array([0.0]))

        self.assertEqual(log_likelihood.shape, (self.sum_stats.m, 1), msg='The log-likelihood has the wrong dimensions')
        self.assertTrue(jnp.all(jnp.isfinite(log_likelihood)), msg='The log-likelihood is not finite')

    def test_log_likelihood_zero_gene_mask(self):

        beta_grid = jnp.linspace(-2, 2, 21)

        full = np.asarray(self.rvlrs.log_likelihood_zero(beta_grid))

        indices = jnp.array([7, 2, 55])
        masked = self.rvlrs.log_likelihood_zero(beta_grid, gene_mask=indices)

        self.assertEqual(masked.shape, (len(indices), len(beta_grid)), msg='The masked log-likelihood has the wrong dimensions')
        self.assertTrue(np.allclose(masked, full[[7, 2, 55]]), msg='The gene mask does not select the requested genes')

    def test_log_likelihood_zero_peaks_near_the_reported_effect(self):

        beta_grid = jnp.linspace(-6, 6, 2401)
        log_likelihood = np.asarray(self.rvlrs.log_likelihood_zero(beta_grid))

        peak = np.asarray(beta_grid)[log_likelihood.argmax(axis=1)]
        beta_hat = np.asarray(self.sum_stats.beta_hat)

        # The reconstruction is not a normal approximation, so the peak need not land on
        # the reported effect size, but the two have to track each other
        self.assertGreater(float(np.corrcoef(peak, beta_hat)[0, 1]), 0.5, msg='The likelihood peak does not track the reported effect size')
        self.assertLess(float(np.median(np.abs(peak - beta_hat))), 1.0, msg='The likelihood peak is far from the reported effect size')

    def test_log_likelihood_zero_is_concave(self):

        beta_grid = jnp.linspace(-5, 5, 501)
        log_likelihood = np.asarray(self.rvlrs.log_likelihood_zero(beta_grid))

        # The gene-level likelihood is a one-parameter exponential family in beta, so its
        # log-likelihood is concave
        second_difference = np.diff(log_likelihood, n=2, axis=1)

        self.assertTrue(np.all(second_difference < 1E-8), msg='The log-likelihood is not concave')

    @staticmethod
    def mid_p_binomial_test(A, R, eta_bar_hat):

        r'''The two-sided mid-p-value of the exact binomial test, from the `scipy` PMF.'''

        return np.array([
            mid_p_value_reference(sp.stats.binom.pmf(np.arange(int(r) + 1), int(r), float(sp.special.expit(e))), int(a))
            for a, r, e in zip(A, R, eta_bar_hat)
        ])

    @staticmethod
    def doubled_tail_binomial_test(A, R, eta_bar_hat):

        r'''The two-sided p-value of the exact binomial test, as twice the smaller tail.'''

        return np.array([
            exact_p_value_reference(sp.stats.binom.pmf(np.arange(int(r) + 1), int(r), float(sp.special.expit(e))), int(a))
            for a, r, e in zip(A, R, eta_bar_hat)
        ])

    @staticmethod
    def binomial_confidence_intervals(A, R, eta_bar_hat, alpha=0.05):

        r'''The exact confidence interval of each gene, by inverting the binomial tails with `scipy`.'''

        return np.array([
            confidence_interval_reference(
                lambda beta, a=int(a), r=int(r), e=float(e): (
                    sp.stats.binom.cdf(a, r, sp.special.expit(beta + e)),
                    sp.stats.binom.sf(a - 1, r, sp.special.expit(beta + e))
                ),
                int(a), int(r), sp.special.logit((int(a) + 0.5) / (int(r) + 1)) - float(e), alpha
            )
            for a, r, e in zip(A, R, eta_bar_hat)
        ])

    @staticmethod
    def zeroth_order_sum_stats(A, R, q):

        r'''Summary statistics carrying the contingency counts and mean covariate values directly.'''

        m = len(A)

        return ScoreSumStats(
            np.array([f'g{i}' for i in range(m)]), np.full(m, '1'), np.linspace(-1, 1, m),
            np.ones(m), np.asarray(R), n=100_000, A=np.asarray(A),
            eta_bar_hat=sp.special.logit(np.asarray(q, dtype=float)), verbose=False
        )

    def test_inference_leaves_the_curve_unchanged(self):

        beta_grid = jnp.linspace(-2, 2, 21)

        log_likelihood, inference = self.rvlrs.log_likelihood_zero(beta_grid, inference=True)

        self.assertEqual(len(inference), 4, msg='Inference should return the exact and mid-p-values and both bounds')
        for name, values in zip(['exact p-values', 'mid-p-values', 'lower bounds', 'upper bounds'], inference):
            self.assertEqual(values.shape, (self.sum_stats.m,), msg=f'The {name} have the wrong dimensions')

        self.assertTrue(np.array_equal(np.asarray(log_likelihood), np.asarray(self.rvlrs.log_likelihood_zero(beta_grid))), msg='Requesting inference changed the log-likelihood')

    def test_log_p_values_are_valid(self):

        _, (log_p_values, log_mid_p_values, _, _) = self.rvlrs.log_likelihood_zero(jnp.array([0.0]), inference=True)

        for name, values in [('exact', log_p_values), ('mid', log_mid_p_values)]:
            values = np.asarray(values)
            self.assertTrue(np.all(np.isfinite(values)), msg=f'The {name} log p-values are not finite')
            self.assertTrue(np.all(values <= 1E-10), msg=f'An {name} p-value exceeds one')

    def test_log_p_values_match_the_doubled_tail_binomial_test(self):

        _, (log_p_values, _, _, _) = self.rvlrs.log_likelihood_zero(jnp.array([0.0]), inference=True)

        expected = self.doubled_tail_binomial_test(self.sum_stats.A, self.sum_stats.R, self.sum_stats.eta_bar_hat)

        self.assertTrue(np.allclose(np.exp(np.asarray(log_p_values)), expected, rtol=1E-8, atol=1E-12), msg='The p-values disagree with the doubled-tail binomial test')

    def test_log_mid_p_values_match_the_mid_p_binomial_test(self):

        _, (_, log_mid_p_values, _, _) = self.rvlrs.log_likelihood_zero(jnp.array([0.0]), inference=True)

        expected = self.mid_p_binomial_test(self.sum_stats.A, self.sum_stats.R, self.sum_stats.eta_bar_hat)

        self.assertTrue(np.allclose(np.exp(np.asarray(log_mid_p_values)), expected, rtol=1E-8, atol=1E-12), msg='The mid-p-values disagree with the mid-p binomial test')

    def test_mid_p_values_sit_half_the_ties_below_the_exact_ones(self):

        # The exact p-value from `scipy` counts the ties in full, the mid-p-value by half
        _, (_, log_mid_p_values, _, _) = self.rvlrs.log_likelihood_zero(jnp.array([0.0]), inference=True)

        for a, r, e, log_p in zip(self.sum_stats.A, self.sum_stats.R, self.sum_stats.eta_bar_hat, np.asarray(log_mid_p_values)):

            a, r, q = int(a), int(r), float(sp.special.expit(e))
            pmf = sp.stats.binom.pmf(np.arange(r + 1), r, q)
            ties = pmf[np.abs(pmf - pmf[a]) <= pmf[a] * 1E-7].sum()

            self.assertAlmostEqual(float(np.exp(log_p)), sp.stats.binomtest(a, r, q).pvalue - 0.5 * ties, places=8, msg='The mid-p-value is not the exact p-value less half the ties')

    def test_mid_p_values_average_one_half_under_the_null(self):

        # Every count a gene could have had, weighted by how likely it is at the null
        R, q = 12, 0.3
        counts = np.arange(R + 1)

        sum_stats = ScoreSumStats(
            np.array([f'k{k}' for k in counts]), np.full(R + 1, '1'), np.linspace(-1, 1, R + 1),
            np.ones(R + 1), np.full(R + 1, R), n=10_000, A=counts,
            eta_bar_hat=np.full(R + 1, sp.special.logit(q)), verbose=False
        )

        _, (_, log_mid_p_values, _, _) = self.single_study_rvlrs(sum_stats).log_likelihood_zero(jnp.array([0.0]), inference=True)

        p = np.exp(np.asarray(log_mid_p_values))
        weights = sp.stats.binom.pmf(np.asarray(sum_stats.A), R, q)

        self.assertAlmostEqual(float(np.sum(weights * p)), 0.5, places=10, msg='The mid-p-value should average one half under the null')
        self.assertLess(float(p.max()), 1.0, msg='The most likely count should not have a p-value of one')

    def test_inference_gene_mask(self):

        _, full = self.rvlrs.log_likelihood_zero(jnp.array([0.0]), inference=True)

        indices = jnp.array([7, 2, 55])
        _, masked = self.rvlrs.log_likelihood_zero(jnp.array([0.0]), gene_mask=indices, inference=True)

        for name, m, f in zip(['exact p-values', 'mid-p-values', 'lower bounds', 'upper bounds'], masked, full):
            self.assertTrue(np.allclose(np.asarray(m), np.asarray(f)[[7, 2, 55]], equal_nan=False), msg=f'The gene mask does not select the requested {name}')

    def test_inference_at_a_large_mac(self):

        # Every gene is evaluated over the support of the largest MAC, so a single large
        # one must not disturb the small ones
        R = np.array([20_000, 20_000, 5, 40])
        A = np.array([2_150, 1_700, 1, 12])
        eta_bar_hat = sp.special.logit(np.array([0.1, 0.1, 0.3, 0.25]))

        sum_stats = ScoreSumStats(
            np.array(['a', 'b', 'c', 'd']), np.full(4, '1'), np.array([0.4, 0.3, 0.2, 0.1]),
            np.ones(4), R, n=500_000, A=A, eta_bar_hat=eta_bar_hat, verbose=False
        )

        _, (log_p_values, log_mid_p_values, beta_lb, beta_ub) = self.single_study_rvlrs(sum_stats).log_likelihood_zero(jnp.array([0.0]), inference=True)

        expected_mid = self.mid_p_binomial_test(sum_stats.A, sum_stats.R, sum_stats.eta_bar_hat)
        expected = self.doubled_tail_binomial_test(sum_stats.A, sum_stats.R, sum_stats.eta_bar_hat)
        expected_ci = self.binomial_confidence_intervals(sum_stats.A, sum_stats.R, sum_stats.eta_bar_hat)

        self.assertTrue(np.allclose(np.exp(np.asarray(log_mid_p_values)), expected_mid, rtol=1E-6, atol=1E-12), msg='The mid-p-values disagree with the mid-p binomial test at a large MAC')
        self.assertTrue(np.allclose(np.exp(np.asarray(log_p_values)), expected, rtol=1E-6, atol=1E-12), msg='The p-values disagree with the doubled-tail binomial test at a large MAC')
        self.assertTrue(np.allclose(np.c_[beta_lb, beta_ub], expected_ci, rtol=CI_RTOL, atol=CI_ATOL), msg='The confidence intervals disagree with the binomial inversion at a large MAC')

        # 300 below the null mean of 2,000 is far into the tail
        far_below = np.asarray(sum_stats.marker) == 'b'
        self.assertLess(float(np.asarray(log_mid_p_values)[far_below][0]), np.log(1E-10), msg='A count far below the null mean should be significant')
        self.assertLess(float(np.asarray(beta_ub)[far_below][0]), 0.0, msg='A count far below the null mean should have an interval below zero')

    def test_inference_accepts_float_counts(self):

        # Counts passed to the constructor by hand are often floats, and index the PMF
        R = np.array([20, 8])
        eta_bar_hat = sp.special.logit(np.array([0.2, 0.4]))

        def inference(A):
            sum_stats = ScoreSumStats(
                np.array(['a', 'b']), np.full(2, '1'), np.array([0.2, 0.1]), np.ones(2), R,
                n=10_000, A=A, eta_bar_hat=eta_bar_hat, verbose=False
            )
            return [np.asarray(x) for x in self.single_study_rvlrs(sum_stats).log_likelihood_zero(jnp.array([0.0]), inference=True)[1]]

        # The counts are rounded onto integers explicitly, so float counts raise no
        # warning about an unsafe cast
        with warnings.catch_warnings():
            warnings.simplefilter('error', FutureWarning)
            floats = inference(np.array([7.0, 3.0]))

        ints = inference(np.array([7, 3]))

        self.assertTrue(np.array_equal(floats[1], ints[1]), msg='Float counts should give the same mid-p-values as integer ones')
        for name, f, i in zip(['p-values', 'lower bounds', 'upper bounds'], [floats[0], floats[2], floats[3]], [ints[0], ints[2], ints[3]]):
            self.assertTrue(np.allclose(f, i, rtol=1E-12, atol=1E-12), msg=f'Float counts should give the same {name} as integer ones')

    def test_confidence_intervals_match_the_binomial_inversion(self):

        _, (_, _, beta_lb, beta_ub) = self.rvlrs.log_likelihood_zero(jnp.array([0.0]), inference=True)

        expected = self.binomial_confidence_intervals(self.sum_stats.A, self.sum_stats.R, self.sum_stats.eta_bar_hat)
        got = np.c_[beta_lb, beta_ub]

        self.assertFalse(np.any(np.isnan(got)), msg='A confidence bound failed to converge')
        self.assertTrue(np.array_equal(np.isinf(got), np.isinf(expected)), msg='The infinite bounds are in the wrong places')
        finite = np.isfinite(expected)
        self.assertTrue(np.allclose(got[finite], expected[finite], rtol=CI_RTOL, atol=CI_ATOL), msg='The confidence intervals disagree with the binomial inversion')

    def test_confidence_intervals_are_one_sided_at_the_edges(self):

        # No carrier is a case, every carrier is a case, and a single carrier who is one
        sum_stats = self.zeroth_order_sum_stats([0, 10, 1], [10, 10, 1], [0.3, 0.3, 0.5])

        _, (_, _, beta_lb, beta_ub) = self.single_study_rvlrs(sum_stats).log_likelihood_zero(jnp.array([0.0]), inference=True)
        A, R = np.asarray(sum_stats.A), np.asarray(sum_stats.R)
        beta_lb, beta_ub = np.asarray(beta_lb), np.asarray(beta_ub)

        self.assertTrue(np.array_equal(np.isneginf(beta_lb), A == 0), msg='The lower bound should be infinite exactly when no carrier is a case')
        self.assertTrue(np.array_equal(np.isposinf(beta_ub), A == R), msg='The upper bound should be infinite exactly when every carrier is a case')
        self.assertTrue(np.all(np.isfinite(beta_lb[A > 0])) and np.all(np.isfinite(beta_ub[A < R])), msg='The other bounds should be finite')

    def test_confidence_intervals_far_from_zero(self):

        # Nearly every carrier is a case, or the carriers are far from the null rate, so
        # the bounds sit well away from zero
        A, R, q = [1999, 99, 299, 250, 1], [2000, 100, 300, 500, 2000], [0.1, 0.1, 0.1, 0.002, 0.1]
        sum_stats = self.zeroth_order_sum_stats(A, R, q)

        _, (_, _, beta_lb, beta_ub) = self.single_study_rvlrs(sum_stats).log_likelihood_zero(jnp.array([0.0]), inference=True)

        expected = self.binomial_confidence_intervals(sum_stats.A, sum_stats.R, sum_stats.eta_bar_hat)

        self.assertTrue(np.allclose(np.c_[beta_lb, beta_ub], expected, rtol=CI_RTOL, atol=CI_ATOL), msg='The confidence intervals far from zero disagree with the binomial inversion')
        self.assertGreater(float(np.max(np.asarray(beta_ub))), 10.0, msg='The test should include a bound beyond ten')

    def test_confidence_intervals_agree_with_the_p_values(self):

        # The interval inverts the same tails the p-value doubles, so zero lies outside it
        # exactly when the p-value is below alpha. Genes within the bound tolerance of
        # alpha could fall either way
        alpha = 0.05
        _, (log_p_values, _, beta_lb, beta_ub) = self.rvlrs.log_likelihood_zero(jnp.array([0.0]), inference=True, alpha=alpha)

        p = np.exp(np.asarray(log_p_values))
        excludes_zero = (np.asarray(beta_lb) > 0) | (np.asarray(beta_ub) < 0)
        clear = np.abs(p - alpha) > 1E-3

        self.assertTrue(np.array_equal(excludes_zero[clear], (p < alpha)[clear]), msg='The confidence intervals disagree with the p-values')

    def test_confidence_intervals_widen_as_alpha_shrinks(self):

        _, (_, _, lb_95, ub_95) = self.rvlrs.log_likelihood_zero(jnp.array([0.0]), inference=True, alpha=0.05)
        _, (_, _, lb_99, ub_99) = self.rvlrs.log_likelihood_zero(jnp.array([0.0]), inference=True, alpha=0.01)

        self.assertTrue(np.all(np.asarray(lb_99) <= np.asarray(lb_95)), msg='A smaller alpha should not raise the lower bound')
        self.assertTrue(np.all(np.asarray(ub_99) >= np.asarray(ub_95)), msg='A smaller alpha should not lower the upper bound')


class TestLogLikelihoodRSS(ScoreTestCase):

    r'''The quadratic baseline, which reads only the reported effect sizes and standard errors.'''

    @classmethod
    def setUpClass(cls):

        cls.sum_stats = cls.unfitted_copy(SUM_STATS)
        cls.rvlrs = cls.single_study_rvlrs(cls.sum_stats)

    def test_log_likelihood_rss(self):

        beta_grid = jnp.linspace(-5, 5, 101)
        log_likelihood = self.rvlrs.log_likelihood_rss(beta_grid)

        self.assertEqual(log_likelihood.shape, (self.sum_stats.m, len(beta_grid)), msg='The log-likelihood has the wrong dimensions')
        self.assertTrue(jnp.all(jnp.isfinite(log_likelihood)), msg='The log-likelihood is not finite')

    def test_log_likelihood_rss_at_a_single_point(self):

        log_likelihood = self.rvlrs.log_likelihood_rss(jnp.array([0.0]))

        self.assertEqual(log_likelihood.shape, (self.sum_stats.m, 1), msg='The log-likelihood has the wrong dimensions')
        self.assertTrue(jnp.all(jnp.isfinite(log_likelihood)), msg='The log-likelihood is not finite')

    def test_log_likelihood_rss_does_not_depend_on_the_global_parameters(self):

        # The global parameters only reach the prior, and a prior is required to build the
        # likelihood, so two very different ones have to give identical curves
        beta_grid = jnp.linspace(-1, 1, 11)

        curves = []
        for omega_hat, sigma2_eta_hat in [(0.05, 0.1), (0.4, 3.0)]:
            sum_stats = self.unfitted_copy(self.sum_stats)
            sum_stats.omega_hat = jnp.asarray(omega_hat)
            sum_stats.sigma2_eta_hat = jnp.asarray(sigma2_eta_hat)
            curves.append(np.asarray(self.single_study_rvlrs(sum_stats).log_likelihood_rss(beta_grid)))

        self.assertTrue(np.all(np.isfinite(curves[0])), msg='The log-likelihood is not finite')
        self.assertTrue(np.array_equal(curves[0], curves[1]), msg='The RSS likelihood should not depend on the global parameters')

    def test_log_likelihood_rss_gene_mask(self):

        beta_grid = jnp.linspace(-2, 2, 21)

        full = np.asarray(self.rvlrs.log_likelihood_rss(beta_grid))

        indices = jnp.array([7, 2, 55])
        masked = self.rvlrs.log_likelihood_rss(beta_grid, gene_mask=indices)

        self.assertEqual(masked.shape, (len(indices), len(beta_grid)), msg='The masked log-likelihood has the wrong dimensions')
        self.assertTrue(np.allclose(masked, full[[7, 2, 55]]), msg='The gene mask does not select the requested genes')

    def test_log_likelihood_rss_boolean_gene_mask(self):

        beta_grid = jnp.linspace(-2, 2, 21)

        full = np.asarray(self.rvlrs.log_likelihood_rss(beta_grid))

        gene_mask = np.zeros(self.sum_stats.m, dtype=bool)
        gene_mask[[3, 11]] = True
        masked = self.rvlrs.log_likelihood_rss(beta_grid, gene_mask=jnp.array(gene_mask))

        self.assertTrue(np.allclose(masked, full[gene_mask]), msg='The boolean gene mask does not select the requested genes')

    def test_log_likelihood_rss_peaks_at_the_reported_effect(self):

        # The curve is a normal density in beta centered at the reported effect size, so
        # its mode is that effect size exactly
        beta_grid = jnp.linspace(-6, 6, 4801)
        log_likelihood = np.asarray(self.rvlrs.log_likelihood_rss(beta_grid))

        peak = np.asarray(beta_grid)[log_likelihood.argmax(axis=1)]
        beta_hat = np.asarray(self.sum_stats.beta_hat)

        spacing = float(beta_grid[1] - beta_grid[0])

        self.assertTrue(np.all(np.abs(peak - beta_hat) <= spacing), msg='The log-likelihood does not peak at the reported effect size')

    def test_log_likelihood_rss_matches_the_normal_density(self):

        beta_grid = jnp.linspace(-3, 3, 51)
        log_likelihood = np.asarray(self.rvlrs.log_likelihood_rss(beta_grid))

        beta_hat = np.asarray(self.sum_stats.beta_hat)
        se_hat = np.asarray(self.sum_stats.se_hat)

        expected = sp.stats.norm.logpdf(
            beta_hat[:, None], loc=np.asarray(beta_grid)[None, :], scale=se_hat[:, None]
        )

        self.assertTrue(np.allclose(log_likelihood, expected, atol=1E-4), msg='The log-likelihood is not the normal log density of the reported effect size')

    def test_log_likelihood_rss_is_concave(self):

        beta_grid = jnp.linspace(-5, 5, 501)
        log_likelihood = np.asarray(self.rvlrs.log_likelihood_rss(beta_grid))

        second_difference = np.diff(log_likelihood, n=2, axis=1)

        self.assertTrue(np.all(second_difference < 1E-8), msg='The log-likelihood is not concave')

    @staticmethod
    def reported_sum_stats(beta_hat, se_hat):

        r'''Summary statistics with the given effect sizes and standard errors, which are all the RSS likelihood reads.'''

        m = len(beta_hat)

        return ScoreSumStats(
            np.array([f'g{i}' for i in range(m)]), np.full(m, '1'), np.asarray(beta_hat, dtype=float),
            np.asarray(se_hat, dtype=float), np.full(m, 20), n=100_000, A=np.full(m, 5),
            eta_bar_hat=np.full(m, sp.special.logit(0.2)), verbose=False
        )

    def test_log_likelihood_rss_inference_leaves_the_curve_unchanged(self):

        beta_grid = jnp.linspace(-2, 2, 21)

        log_likelihood, inference = self.rvlrs.log_likelihood_rss(beta_grid, inference=True)

        self.assertEqual(len(inference), 3, msg='Inference should return the p-values and both bounds')
        for name, values in zip(['p-values', 'lower bounds', 'upper bounds'], inference):
            self.assertEqual(values.shape, (self.sum_stats.m,), msg=f'The {name} have the wrong dimensions')

        self.assertTrue(np.array_equal(np.asarray(log_likelihood), np.asarray(self.rvlrs.log_likelihood_rss(beta_grid))), msg='Requesting inference changed the log-likelihood')

    def test_log_likelihood_rss_log_p_values_are_valid(self):

        _, (log_p_values, _, _) = self.rvlrs.log_likelihood_rss(jnp.array([0.0]), inference=True)
        log_p_values = np.asarray(log_p_values)

        self.assertTrue(np.all(np.isfinite(log_p_values)), msg='The log p-values are not finite')
        self.assertTrue(np.all(log_p_values <= 1E-10), msg='A p-value exceeds one')

    def test_log_likelihood_rss_log_p_values_match_the_wald_test(self):

        _, (log_p_values, _, _) = self.rvlrs.log_likelihood_rss(jnp.array([0.0]), inference=True)

        z = np.asarray(self.sum_stats.beta_hat) / np.asarray(self.sum_stats.se_hat)
        expected = 2 * sp.stats.norm.sf(np.abs(z))

        self.assertTrue(np.allclose(np.exp(np.asarray(log_p_values)), expected, rtol=1E-8, atol=1E-12), msg='The p-values disagree with the two-sided Wald test')

    def test_log_likelihood_rss_log_p_values_are_symmetric_in_the_effect(self):

        # The test is two-sided, so an effect and its negation are equally significant
        beta_hat, se_hat = np.array([0.3, 1.2, 2.5]), np.array([0.5, 0.4, 0.6])

        # The genes are ordered by effect size, so negating the effects reverses them, and
        # the two are matched up by marker
        log_p_values = []
        for sign in (1, -1):
            rvlrs = self.single_study_rvlrs(self.reported_sum_stats(sign * beta_hat, se_hat))
            _, (lpv, _, _) = rvlrs.log_likelihood_rss(jnp.array([0.0]), inference=True)
            log_p_values.append(np.asarray(lpv)[np.argsort(rvlrs.marker)])
        positive, negative = log_p_values

        self.assertTrue(np.allclose(positive, negative, rtol=1E-12, atol=1E-12), msg='Negating the effect size changed the p-value')
        self.assertTrue(np.all(np.asarray(negative) <= 1E-10), msg='A negative effect size gave a p-value above one')

    def test_log_likelihood_rss_log_p_values_far_into_the_tail(self):

        # A z score of 40 has a p-value below the smallest double, so it is only
        # representable on the log scale
        _, (log_p_values, _, _) = self.single_study_rvlrs(self.reported_sum_stats([8.0, -8.0], [0.2, 0.2])).log_likelihood_rss(jnp.array([0.0]), inference=True)

        expected = sp.stats.norm.logsf(40.0) + np.log(2)

        self.assertTrue(np.all(np.isfinite(np.asarray(log_p_values))), msg='The log p-values far into the tail are not finite')
        self.assertTrue(np.allclose(np.asarray(log_p_values), expected, rtol=1E-8), msg='The log p-values far into the tail are incorrect')

    def test_log_likelihood_rss_confidence_intervals_match_the_wald_interval(self):

        alpha = 0.05
        _, (_, beta_lb, beta_ub) = self.rvlrs.log_likelihood_rss(jnp.array([0.0]), inference=True, alpha=alpha)

        beta_hat, se_hat = np.asarray(self.sum_stats.beta_hat), np.asarray(self.sum_stats.se_hat)
        crit = sp.stats.norm.isf(alpha / 2)

        self.assertTrue(np.all(np.asarray(beta_lb) < np.asarray(beta_ub)), msg='A lower bound is not below its upper bound')
        self.assertTrue(np.allclose(np.asarray(beta_lb), beta_hat - crit * se_hat), msg='The lower bounds disagree with the Wald interval')
        self.assertTrue(np.allclose(np.asarray(beta_ub), beta_hat + crit * se_hat), msg='The upper bounds disagree with the Wald interval')

    def test_log_likelihood_rss_confidence_intervals_agree_with_the_p_values(self):

        # Effects on either side of zero, with z scores of 0.5, 1.5, 2.5 and 4 in size, so
        # that some genes are significant at alpha = 0.05 and some are not
        beta_hat, se_hat = np.array([0.25, -0.75, 1.25, -2.0]), np.full(4, 0.5)

        alpha = 0.05
        _, (log_p_values, beta_lb, beta_ub) = self.single_study_rvlrs(self.reported_sum_stats(beta_hat, se_hat)).log_likelihood_rss(jnp.array([0.0]), inference=True, alpha=alpha)

        p = np.exp(np.asarray(log_p_values))
        excludes_zero = (np.asarray(beta_lb) > 0) | (np.asarray(beta_ub) < 0)

        self.assertTrue(np.any(p < alpha) and np.any(p > alpha), msg='The test should include genes on both sides of alpha')
        self.assertTrue(np.array_equal(excludes_zero, p < alpha), msg='The confidence intervals disagree with the p-values')

    def test_log_likelihood_rss_confidence_intervals_widen_as_alpha_shrinks(self):

        _, (_, lb_95, ub_95) = self.rvlrs.log_likelihood_rss(jnp.array([0.0]), inference=True, alpha=0.05)
        _, (_, lb_99, ub_99) = self.rvlrs.log_likelihood_rss(jnp.array([0.0]), inference=True, alpha=0.01)

        self.assertTrue(np.all(np.asarray(lb_99) < np.asarray(lb_95)), msg='A smaller alpha should lower the lower bound')
        self.assertTrue(np.all(np.asarray(ub_99) > np.asarray(ub_95)), msg='A smaller alpha should raise the upper bound')

    def test_log_likelihood_rss_inference_gene_mask(self):

        _, full = self.rvlrs.log_likelihood_rss(jnp.array([0.0]), inference=True)

        indices = jnp.array([7, 2, 55])
        _, masked = self.rvlrs.log_likelihood_rss(jnp.array([0.0]), gene_mask=indices, inference=True)

        gene_mask = np.zeros(self.sum_stats.m, dtype=bool)
        gene_mask[[3, 11]] = True
        _, boolean = self.rvlrs.log_likelihood_rss(jnp.array([0.0]), gene_mask=jnp.array(gene_mask), inference=True)

        for name, m, b, f in zip(['p-values', 'lower bounds', 'upper bounds'], masked, boolean, full):
            self.assertTrue(np.allclose(np.asarray(m), np.asarray(f)[[7, 2, 55]]), msg=f'The gene mask does not select the requested {name}')
            self.assertTrue(np.allclose(np.asarray(b), np.asarray(f)[gene_mask]), msg=f'The boolean gene mask does not select the requested {name}')


class TestScoreRVLRSEB(ScoreTestCase):

    r'''The EB likelihood of a single study, on the full prior from `fit_eb`.

    A single study has no study axis, so the diagnostics are one object and the summary
    has one entry per gene, as for the likelihood of that study alone.
    '''

    @classmethod
    def setUpClass(cls):

        cls.eb, (cls.converged, _, _) = cls.fitted_eb(SUM_STATS)
        cls.sum_stats = cls.eb.sum_stats
        cls.options = FAST_EB_OPTIONS

        # A single study keeps the order of its summary statistics, so the arrays of
        # self.sum_stats line up with the rows of every curve here
        cls.rvlrs = ScoreRVLRS(cls.eb, verbose=False)

    def test_the_fixture_converged(self):

        self.assertTrue(self.converged, msg='The covariate prior did not converge, so it was never saved')

    def test_init_requires_the_prior(self):

        eb, _ = self.fitted_globals(self.sum_stats, inf_R=MAX_MAC)
        eb.sum_stats.fit_contingency_counts(verbose=False)

        with self.assertRaises(RuntimeError, msg='Building the likelihood before fitting the prior should raise'):
            ScoreRVLRS(eb, verbose=False)

    def test_init_requires_the_contingency_counts(self):

        # fit_simple_eb sets the prior without the local parameters, so the two guards can
        # be reached independently
        eb, _ = self.fitted_globals(self.sum_stats, inf_R=MAX_MAC)
        eb.fit_simple_eb(verbose=False)

        with self.assertRaises(RuntimeError, msg='Building the likelihood before the local parameters should raise'):
            ScoreRVLRS(eb, verbose=False)

    def test_log_likelihood_eb(self):

        beta_grid = jnp.linspace(-2, 2, 11)
        log_likelihood, _, _, _, _, _ = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), beta_grid, hmc_options=self.options.hmc_options, verbose=False
        )

        self.assertEqual(log_likelihood.shape, (self.sum_stats.m, len(beta_grid)), msg='The log-likelihood has the wrong dimensions')
        self.assertTrue(np.all(np.isfinite(np.asarray(log_likelihood))), msg='The log-likelihood is not finite')

    def test_log_likelihood_eb_gene_mask(self):

        beta_grid = jnp.linspace(-2, 2, 11)
        indices = jnp.array([3, 1, 9])

        log_likelihood, _, _, _, _, _ = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), beta_grid, gene_mask=indices, hmc_options=self.options.hmc_options, verbose=False
        )

        self.assertEqual(log_likelihood.shape, (len(indices), len(beta_grid)), msg='The masked log-likelihood has the wrong dimensions')
        self.assertTrue(np.all(np.isfinite(np.asarray(log_likelihood))), msg='The masked log-likelihood is not finite')

    @staticmethod
    def poisson_binomial_pmf(eta):

        r'''The PMF of the count at the null for one draw, by direct convolution, as the reference.'''

        pmf = np.array([1.0])
        for q in sp.special.expit(np.asarray(eta)):
            pmf = np.convolve(pmf, [1 - q, q])

        return pmf

    @classmethod
    def averaged_tail_confidence_interval(cls, draws, A, alpha=0.05):

        r'''The confidence interval that inverts the tails of the PMF averaged over the draws.'''

        R = draws.shape[-1]

        def tails(beta):
            pmfs = [cls.poisson_binomial_pmf(eta + beta) for eta in draws]
            return np.mean([pmf[:A + 1].sum() for pmf in pmfs]), np.mean([pmf[A:].sum() for pmf in pmfs])

        centre = sp.special.logit((A + 0.5) / (R + 1)) - draws.mean()

        return confidence_interval_reference(tails, A, R, centre, alpha)

    def test_inference_eb(self):

        indices = jnp.array([3, 1, 9])

        # More than one chain, since the mean has to run over the draws of every chain
        for num_chains in [1, 3]:
            _, log_p_values, log_mid_p_values, beta_lb, beta_ub, _ = self.rvlrs.log_likelihood_eb(
                jax.random.PRNGKey(2), jnp.linspace(-2, 2, 11), gene_mask=indices,
                num_chains=num_chains, hmc_options=self.options.hmc_options, verbose=False
            )

            for name, values in [('exact', log_p_values), ('mid', log_mid_p_values)]:
                values = np.asarray(values)
                self.assertEqual(values.shape, (len(indices),), msg=f'The {name} log p-values have the wrong dimensions')
                self.assertTrue(np.all(np.isfinite(values)), msg=f'The {name} log p-values are not finite')
                self.assertTrue(np.all(values <= 1E-10), msg=f'An {name} p-value exceeds one with {num_chains} chains')

            beta_lb, beta_ub = np.asarray(beta_lb), np.asarray(beta_ub)
            self.assertEqual(beta_lb.shape, (len(indices),), msg='The lower bounds have the wrong dimensions')
            self.assertEqual(beta_ub.shape, (len(indices),), msg='The upper bounds have the wrong dimensions')
            self.assertFalse(np.any(np.isnan(beta_lb)) or np.any(np.isnan(beta_ub)), msg=f'A confidence bound failed to converge with {num_chains} chains')
            self.assertTrue(np.all(beta_lb <= beta_ub), msg='A lower bound exceeds its upper bound')

    def test_log_p_values_eb_average_the_draws(self):

        feasible, = np.nonzero(np.asarray(self.rvlrs.eb_feasible))
        indices = jnp.asarray(feasible[:4])

        _, log_p_values, log_mid_p_values, _, _, _, diagnostics = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), jnp.array([0.0]), gene_mask=indices, num_chains=2,
            return_diagnostics=True, hmc_options=self.options.hmc_options, verbose=False
        )

        for position, gene in enumerate(np.asarray(indices)):

            draws = np.asarray(diagnostics.eta_samples_for_gene(position))
            draws = draws.reshape(-1, draws.shape[-1])
            A = int(self.sum_stats.A[gene])
            pmfs = [self.poisson_binomial_pmf(eta) for eta in draws]

            expected = np.mean([exact_p_value_reference(pmf, A) for pmf in pmfs])
            expected_mid = np.mean([mid_p_value_reference(pmf, A) for pmf in pmfs])

            self.assertAlmostEqual(float(np.exp(log_p_values[position])), expected, places=6, msg='The p-value is not the mean of the doubled-tail p-value over the draws')
            self.assertAlmostEqual(float(np.exp(log_mid_p_values[position])), expected_mid, places=6, msg='The mid-p-value is not the mean of the mid-p-value over the draws')

    def test_confidence_intervals_eb_invert_the_averaged_tails(self):

        # Genes with and without cases, so that both bounds are root-found
        A = np.asarray(self.sum_stats.A)
        feasible = np.asarray(self.rvlrs.eb_feasible)
        with_cases, = np.nonzero(feasible & (A > 0))
        without_cases, = np.nonzero(feasible & (A == 0))
        indices = jnp.asarray(np.concatenate((with_cases[:3], without_cases[:1])))

        _, _, _, beta_lb, beta_ub, _, diagnostics = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), jnp.array([0.0]), gene_mask=indices, num_chains=2,
            return_diagnostics=True, hmc_options=self.options.hmc_options, verbose=False
        )

        for position, gene in enumerate(np.asarray(indices)):

            draws = np.asarray(diagnostics.eta_samples_for_gene(position))
            draws = draws.reshape(-1, draws.shape[-1])

            expected_lb, expected_ub = self.averaged_tail_confidence_interval(draws, int(A[gene]))

            for name, got, expected in [('lower', beta_lb[position], expected_lb), ('upper', beta_ub[position], expected_ub)]:
                if np.isinf(expected):
                    self.assertEqual(float(got), expected, msg=f'The {name} bound should be infinite')
                else:
                    self.assertAlmostEqual(float(got), expected, delta=CI_ATOL + CI_RTOL * abs(expected), msg=f'The {name} bound does not invert the averaged tail')

    def test_confidence_intervals_eb_are_one_sided_at_the_edges(self):

        feasible, = np.nonzero(np.asarray(self.rvlrs.eb_feasible))

        _, _, _, beta_lb, beta_ub, _ = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), jnp.array([0.0]), gene_mask=jnp.asarray(feasible),
            hmc_options=self.options.hmc_options, verbose=False
        )

        A, R = np.asarray(self.sum_stats.A)[feasible], np.asarray(self.sum_stats.R)[feasible]

        self.assertTrue(np.array_equal(np.isneginf(np.asarray(beta_lb)), A == 0), msg='The lower bound should be infinite exactly when no carrier is a case')
        self.assertTrue(np.array_equal(np.isposinf(np.asarray(beta_ub)), A == R), msg='The upper bound should be infinite exactly when every carrier is a case')

    def test_confidence_intervals_eb_widen_as_alpha_shrinks(self):

        indices = jnp.array([3, 1, 9])

        # The same key gives the same draws, so only alpha differs between the calls
        def bounds(alpha):
            _, _, _, beta_lb, beta_ub, _ = self.rvlrs.log_likelihood_eb(
                jax.random.PRNGKey(2), jnp.array([0.0]), gene_mask=indices, alpha=alpha,
                hmc_options=self.options.hmc_options, verbose=False
            )
            return np.asarray(beta_lb), np.asarray(beta_ub)

        lb_95, ub_95 = bounds(0.05)
        lb_99, ub_99 = bounds(0.01)

        self.assertTrue(np.all(lb_99 <= lb_95), msg='A smaller alpha should not raise the lower bound')
        self.assertTrue(np.all(ub_99 >= ub_95), msg='A smaller alpha should not lower the upper bound')

    def test_inference_eb_tracks_the_zeroth_order_inference(self):

        # Every draw shares the mean and the variance of the count at the null with the
        # zeroth-order model, so the two should mostly agree
        feasible, = np.nonzero(np.asarray(self.rvlrs.eb_feasible))
        indices = jnp.asarray(feasible)

        _, *eb, _ = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), jnp.array([0.0]), gene_mask=indices,
            hmc_options=self.options.hmc_options, verbose=False
        )
        _, zero = self.rvlrs.log_likelihood_zero(jnp.array([0.0]), gene_mask=indices, inference=True)

        for name, e, z in zip(['p-values', 'mid-p-values'], eb[:2], zero[:2]):
            self.assertLess(float(np.median(np.abs(np.exp(np.asarray(e)) - np.exp(np.asarray(z))))), 0.05, msg=f'The EB {name} do not track the zeroth-order ones')

        for name, e, z in zip(['lower bounds', 'upper bounds'], eb[2:], zero[2:]):
            e, z = np.asarray(e), np.asarray(z)
            self.assertTrue(np.array_equal(np.isinf(e), np.isinf(z)), msg=f'The EB {name} are infinite for different genes')
            finite = np.isfinite(e)
            self.assertLess(float(np.median(np.abs(e[finite] - z[finite]))), 0.25, msg=f'The EB {name} do not track the zeroth-order ones')

    def test_log_likelihood_eb_rejects_a_bad_chain_count(self):

        with self.assertRaises(ValueError, msg='A non-positive number of chains should raise'):
            self.rvlrs.log_likelihood_eb(
                jax.random.PRNGKey(2), jnp.array([0.0]), num_chains=0,
                hmc_options=self.options.hmc_options, verbose=False
            )

    def test_log_likelihood_eb_returns_no_diagnostics_by_default(self):

        # The draws are large, so the default has to stop at the cheap per-gene summary
        # rather than carry them
        returned = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), jnp.linspace(-2, 2, 11),
            hmc_options=self.options.hmc_options, verbose=False
        )

        self.assertEqual(len(returned), 6, msg='The default call should return the likelihood, the inference, and the summary alone')

        log_likelihood, log_p_values, log_mid_p_values, beta_lb, beta_ub, summary = returned

        self.assertIsInstance(log_likelihood, jax.Array, msg='The default call should return the likelihood first')
        for name, values in [('log p-values', log_p_values), ('log mid-p-values', log_mid_p_values), ('lower bounds', beta_lb), ('upper bounds', beta_ub)]:
            self.assertIsInstance(values, jax.Array, msg=f'The default call should return the {name} as an array')
        self.assertIsInstance(summary, cov.EBSummary, msg='The default call should return a summary')

    def test_log_likelihood_eb_summary(self):

        indices = jnp.array([3, 1, 9])
        num_chains = 2

        _, _, _, _, _, summary = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), jnp.linspace(-2, 2, 11), gene_mask=indices,
            num_chains=num_chains, hmc_options=self.options.hmc_options, verbose=False
        )

        # One number per gene, so the summary stays cheap enough to always return
        for name, values in zip(summary._fields, summary):
            self.assertEqual(values.shape, (len(indices),), msg=f'The {name} summary has the wrong dimensions')
            self.assertTrue(np.all(np.isfinite(np.asarray(values))), msg=f'The {name} summary is not finite')

        self.assertTrue(np.all(np.asarray(summary.accept_prob) >= 0.0), msg='The acceptance probability is negative')
        self.assertTrue(np.all(np.asarray(summary.accept_prob) <= 1.0), msg='The acceptance probability exceeds one')
        self.assertTrue(np.all(np.asarray(summary.step_size) > 0.0), msg='The step size is not positive')
        self.assertTrue(np.all(np.asarray(summary.start_error) >= 0.0), msg='The starting residual is negative')

    def test_log_likelihood_eb_summary_reduces_over_the_chains(self):

        indices = jnp.array([3, 1, 9])
        num_chains = 3

        _, _, _, _, _, summary, diagnostics = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), jnp.linspace(-2, 2, 11), gene_mask=indices,
            num_chains=num_chains, return_diagnostics=True,
            hmc_options=self.options.hmc_options, verbose=False
        )

        # The summary is the per-chain diagnostics reduced in the direction a bad chain
        # shows up in, so the worst chain of a gene is what is reported
        self.assertTrue(
            np.allclose(np.asarray(summary.accept_prob), np.asarray(diagnostics.mean_accept_prob().mean(axis=-1))),
            msg='The summarized acceptance probability is not the mean over the chains'
        )
        self.assertTrue(
            np.array_equal(np.asarray(summary.step_size), np.asarray(diagnostics.step_size.min(axis=-1))),
            msg='The summarized step size is not the minimum over the chains'
        )
        self.assertTrue(
            np.array_equal(np.asarray(summary.start_error), np.asarray(diagnostics.start_error.max(axis=-1))),
            msg='The summarized starting residual is not the maximum over the chains'
        )

    def test_log_likelihood_eb_diagnostics_do_not_change_the_likelihood(self):

        beta_grid = jnp.linspace(-2, 2, 11)
        indices = jnp.array([3, 1, 9])

        without, _, _, _, _, _ = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(4), beta_grid, gene_mask=indices,
            hmc_options=self.options.hmc_options, verbose=False
        )
        with_diagnostics, _, _, _, _, _, _ = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(4), beta_grid, gene_mask=indices, return_diagnostics=True,
            hmc_options=self.options.hmc_options, verbose=False
        )

        # Asking for the draws only changes what is kept, never what is sampled
        self.assertTrue(
            np.array_equal(np.asarray(without), np.asarray(with_diagnostics)),
            msg='Requesting diagnostics changed the likelihood'
        )

    def test_log_likelihood_eb_diagnostics(self):

        beta_grid = jnp.linspace(-2, 2, 11)
        indices = jnp.array([3, 1, 9])

        num_samples = self.options.hmc_options.num_samples

        log_likelihood, _, _, _, _, _, diagnostics = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), beta_grid, gene_mask=indices, return_diagnostics=True,
            hmc_options=self.options.hmc_options, verbose=False
        )

        self.assertEqual(log_likelihood.shape, (len(indices), len(beta_grid)), msg='The log-likelihood has the wrong dimensions')

        self.assertEqual(diagnostics.n_genes, len(indices), msg='The diagnostics describe the wrong number of genes')
        self.assertEqual(diagnostics.num_chains, 1, msg='The diagnostics report the wrong number of chains')
        self.assertEqual(diagnostics.num_samples, num_samples, msg='The diagnostics report the wrong number of samples')

        # The genes are reported in the order they were requested, which is the order of
        # the rows of the likelihood
        self.assertTrue(np.array_equal(np.asarray(diagnostics.gene_mask), np.asarray(indices)), msg='The diagnostics lost the gene order')
        self.assertTrue(np.array_equal(np.asarray(diagnostics.R), np.asarray(self.sum_stats.R[indices])), msg='The diagnostics report the wrong carrier counts')

        self.assertEqual(diagnostics.accept_prob.shape, (len(indices), 1, num_samples), msg='The acceptance probabilities have the wrong dimensions')
        self.assertEqual(diagnostics.step_size.shape, (len(indices), 1), msg='The step sizes have the wrong dimensions')
        self.assertEqual(diagnostics.start_error.shape, (len(indices), 1), msg='The starting residuals have the wrong dimensions')
        self.assertEqual(diagnostics.mean_accept_prob().shape, (len(indices), 1), msg='The mean acceptance probabilities have the wrong dimensions')

        self.assertTrue(np.all(np.asarray(diagnostics.step_size) > 0), msg='A tuned step size is not positive')

        # Every chain has to begin on the constraint surface, since the integrator only
        # preserves constraints that already hold
        tol = cov.HMCFeasibleStartOptions().tol
        self.assertTrue(np.all(np.asarray(diagnostics.start_error) < tol), msg='A chain started off the constraint surface')
        self.assertTrue(np.all(np.asarray(diagnostics.accept_prob) >= 0), msg='An acceptance probability is negative')
        self.assertTrue(np.all(np.asarray(diagnostics.accept_prob) <= 1), msg='An acceptance probability exceeds one')

    def test_log_likelihood_eb_diagnostics_strata(self):

        beta_grid = jnp.linspace(-2, 2, 11)

        _, _, _, _, _, _, diagnostics = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), beta_grid, return_diagnostics=True,
            hmc_options=self.options.hmc_options, verbose=False
        )

        R_max = np.asarray(diagnostics.R_max)

        # Every gene lands in the stratum of its padded carrier count, and the draws of a
        # stratum are padded to that width
        self.assertEqual(diagnostics.strata, sorted(set(R_max.tolist())), msg='The strata do not cover the padded carrier counts')

        for R_max_stratum in diagnostics.strata:

            stratum_size = int((R_max == R_max_stratum).sum())
            expected = (stratum_size, 1, self.options.hmc_options.num_samples, R_max_stratum)

            self.assertEqual(diagnostics.eta_samples[R_max_stratum].shape, expected, msg='A stratum of draws has the wrong dimensions')
            self.assertTrue(np.all(np.isfinite(np.asarray(diagnostics.eta_samples[R_max_stratum]))), msg='The draws are not finite')

    def test_log_likelihood_eb_diagnostics_for_one_gene(self):

        beta_grid = jnp.linspace(-2, 2, 11)
        indices = jnp.array([3, 1, 9])

        _, _, _, _, _, _, diagnostics = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), beta_grid, gene_mask=indices, return_diagnostics=True,
            hmc_options=self.options.hmc_options, verbose=False
        )

        num_samples = self.options.hmc_options.num_samples

        for i in range(len(indices)):

            R = int(self.sum_stats.R[indices[i]])
            eta_samples = diagnostics.eta_samples_for_gene(i)

            # The padded coordinates are dropped, leaving one coordinate per real carrier
            self.assertEqual(eta_samples.shape, (1, num_samples, R), msg='The trimmed draws have the wrong dimensions')

            self.assertTrue(np.all(np.isfinite(np.asarray(eta_samples))), msg='The trimmed draws are not finite')

            # Only the padded coordinates are dropped, and those enter neither constraint,
            # so trimming cannot move the score or the Fisher information of the draws
            R_max_stratum, row = diagnostics._locate[i]
            padded = diagnostics.eta_samples[R_max_stratum][row]
            mask = jnp.arange(R_max_stratum) < R

            sigma = jsp.special.expit(eta_samples)
            sigma_padded = jsp.special.expit(padded) * mask

            self.assertTrue(
                np.allclose(np.asarray(sigma.sum(axis=-1)), np.asarray(sigma_padded.sum(axis=-1))),
                msg='Trimming the draws changed the score they reproduce'
            )
            self.assertTrue(
                np.allclose(
                    np.asarray((sigma * (1 - sigma)).sum(axis=-1)),
                    np.asarray((sigma_padded * (1 - sigma_padded)).sum(axis=-1))
                ),
                msg='Trimming the draws changed the Fisher information they reproduce'
            )

    def test_log_likelihood_eb_diagnostics_with_a_boolean_mask(self):

        beta_grid = jnp.linspace(-2, 2, 11)

        mask = jnp.zeros(self.sum_stats.m, dtype=bool).at[jnp.array([2, 5])].set(True)

        log_likelihood, _, _, _, _, _, diagnostics = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), beta_grid, gene_mask=mask, return_diagnostics=True,
            hmc_options=self.options.hmc_options, verbose=False
        )

        self.assertEqual(log_likelihood.shape, (2, len(beta_grid)), msg='The masked log-likelihood has the wrong dimensions')

        # A boolean selection is resolved to indices, so the diagnostics can name the
        # genes they describe
        self.assertTrue(np.array_equal(np.asarray(diagnostics.gene_mask), np.array([2, 5])), msg='The boolean mask was not resolved to indices')

    def test_log_likelihood_eb_multiple_chains(self):

        beta_grid = jnp.linspace(-2, 2, 11)
        indices = jnp.array([3, 1])

        num_chains = 3
        num_samples = self.options.hmc_options.num_samples

        log_likelihood, _, _, _, _, _, diagnostics = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), beta_grid, gene_mask=indices, num_chains=num_chains,
            return_diagnostics=True, hmc_options=self.options.hmc_options, verbose=False
        )

        self.assertEqual(log_likelihood.shape, (len(indices), len(beta_grid)), msg='The log-likelihood has the wrong dimensions')
        self.assertTrue(np.all(np.isfinite(np.asarray(log_likelihood))), msg='The log-likelihood is not finite')

        self.assertEqual(diagnostics.num_chains, num_chains, msg='The diagnostics report the wrong number of chains')
        self.assertEqual(diagnostics.accept_prob.shape, (len(indices), num_chains, num_samples), msg='The acceptance probabilities have the wrong dimensions')
        self.assertEqual(diagnostics.step_size.shape, (len(indices), num_chains), msg='The step sizes have the wrong dimensions')
        self.assertEqual(diagnostics.start_error.shape, (len(indices), num_chains), msg='The starting residuals have the wrong dimensions')

        for i in range(len(indices)):

            eta_samples = np.asarray(diagnostics.eta_samples_for_gene(i))

            self.assertEqual(eta_samples.shape[0], num_chains, msg='The trimmed draws lost the chain axis')

            # Independent keys per chain, so no two chains can coincide
            self.assertFalse(np.array_equal(eta_samples[0], eta_samples[1]), msg='Two chains produced identical draws')

    def test_log_likelihood_eb_diagnostics_sampler_is_healthy(self):

        # Every gene of the fixture should sample properly, which is what makes the
        # mixing statistics meaningful rather than a report of a frozen chain
        _, _, _, _, _, _, diagnostics = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), jnp.linspace(-2, 2, 11), num_chains=2,
            return_diagnostics=True, hmc_options=cov.HMCOptions(num_warmup=200, num_samples=200),
            verbose=False
        )

        tol = cov.HMCFeasibleStartOptions().tol

        self.assertTrue(np.all(np.asarray(diagnostics.start_error) < tol), msg='A gene started off the constraint surface')
        self.assertTrue(np.all(np.asarray(diagnostics.step_size) > 1E-6), msg='A step size collapsed, so that chain never moved')
        self.assertGreater(float(np.asarray(diagnostics.mean_accept_prob()).min()), 0.3, msg='A gene rejected most of its proposals')

        # A frozen chain reports no statistic at all, so finiteness here is the end-to-end
        # check that every gene actually sampled
        self.assertTrue(np.all(np.isfinite(diagnostics.rhat())), msg='A gene produced no mixing statistic')
        self.assertTrue(np.all(np.isfinite(diagnostics.ess())), msg='A gene produced no effective sample size')

    def test_log_likelihood_eb_diagnostics_mixing(self):

        beta_grid = jnp.linspace(-2, 2, 11)
        indices = jnp.array([3, 1])

        num_chains = 3
        hmc_options = cov.HMCOptions(num_warmup=100, num_samples=200)

        _, _, _, _, _, _, diagnostics = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), beta_grid, gene_mask=indices, num_chains=num_chains,
            return_diagnostics=True, hmc_options=hmc_options, verbose=False
        )

        rhat = np.asarray(diagnostics.rhat())
        ess = np.asarray(diagnostics.ess())

        self.assertEqual(rhat.shape, (len(indices),), msg='The gene level statistic has the wrong dimensions')
        self.assertEqual(ess.shape, (len(indices),), msg='The gene level effective sample size has the wrong dimensions')

        # Every gene of the fixture samples properly, so every statistic is a number. A
        # nan or an inf here means a chain froze rather than mixed
        self.assertTrue(np.all(np.isfinite(rhat)), msg='A gene produced no statistic')
        self.assertTrue(np.all(np.isfinite(ess)), msg='A gene produced no effective sample size')

        self.assertTrue(np.all(rhat >= 1.0 - 1E-2), msg='The statistic fell below one')
        self.assertTrue(np.all(ess > 0), msg='An effective sample size is not positive')

        # Correlated draws cannot be worth more than independent ones
        self.assertTrue(np.all(ess <= num_chains * hmc_options.num_samples * 1.1), msg='The effective sample size exceeds the number of draws')

        for i in range(len(indices)):

            R = int(self.sum_stats.R[indices[i]])

            # One statistic per real carrier, and the gene level number is the worst of them
            self.assertEqual(diagnostics.rhat_for_gene(i).shape, (R,), msg='The per-coordinate statistic has the wrong dimensions')
            self.assertEqual(diagnostics.ess_for_gene(i).shape, (R,), msg='The per-coordinate effective sample size has the wrong dimensions')

            self.assertAlmostEqual(float(rhat[i]), float(np.nanmax(diagnostics.rhat_for_gene(i))), places=10, msg='The gene level statistic is not the worst coordinate')
            self.assertAlmostEqual(float(ess[i]), float(np.nanmin(diagnostics.ess_for_gene(i))), places=10, msg='The gene level effective sample size is not the worst coordinate')

    def test_log_likelihood_eb_diagnostics_mixing_from_one_chain(self):

        beta_grid = jnp.linspace(-2, 2, 11)
        indices = jnp.array([1])

        _, _, _, _, _, _, diagnostics = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), beta_grid, gene_mask=indices, return_diagnostics=True,
            hmc_options=cov.HMCOptions(num_warmup=100, num_samples=200), verbose=False
        )

        # This gene mixes, so splitting its one chain is enough to give both statistics
        # without ever asking for a second chain
        self.assertGreater(float(diagnostics.mean_accept_prob().min()), 0.1, msg='The sampler did not mix on this gene')

        self.assertTrue(np.all(np.isfinite(np.asarray(diagnostics.rhat()))), msg='A single chain gave no statistic')
        self.assertTrue(np.all(np.isfinite(np.asarray(diagnostics.ess()))), msg='A single chain gave no effective sample size')

    def test_log_likelihood_eb_diagnostics_converged(self):

        beta_grid = jnp.linspace(-2, 2, 11)
        indices = jnp.array([3, 1])

        _, _, _, _, _, _, diagnostics = self.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), beta_grid, gene_mask=indices, num_chains=2,
            return_diagnostics=True, hmc_options=cov.HMCOptions(num_warmup=100, num_samples=200), verbose=False
        )

        self.assertEqual(diagnostics.converged().shape, (len(indices),), msg='The verdict has the wrong dimensions')
        self.assertEqual(diagnostics.converged().dtype, jnp.bool_, msg='The verdict is not boolean')

        # Thresholds that nothing can pass
        self.assertFalse(bool(jnp.any(diagnostics.converged(max_rhat=1.0, min_ess=1E9))), msg='A gene passed an impossible threshold')

        # Thresholds nothing can fail, given that every gene of the fixture sampled. A
        # gene with no statistic would still fail, which is the point of requiring a
        # finite one
        self.assertTrue(bool(np.all(diagnostics.converged(max_rhat=np.inf, min_ess=0.0))), msg='A gene failed a threshold it cannot fail')


class TestLogLikelihoodEBWithTheSimplePrior(ScoreTestCase):

    r'''The EB likelihood on the closed-form prior from `fit_simple_eb`.'''

    def test_log_likelihood_eb_with_the_simple_prior(self):

        sum_stats = SUM_STATS.sample(jax.random.PRNGKey(0), 40)
        eb, _ = self.fitted_globals(sum_stats, inf_R=MAX_MAC)
        eb.sum_stats.fit_contingency_counts(verbose=False)
        eb.fit_simple_eb(verbose=False)

        hmc_options = cov.HMCOptions(num_warmup=20, num_samples=10)
        beta_grid = jnp.linspace(-2, 2, 11)

        # The prior that fit_simple_eb writes has to be usable by the EB
        # likelihood, which is the only reason to fit it
        log_likelihood, _, _, _, _, _ = ScoreRVLRS(eb, verbose=False).log_likelihood_eb(
            jax.random.PRNGKey(2), beta_grid, hmc_options=hmc_options, verbose=False
        )

        self.assertEqual(log_likelihood.shape, (sum_stats.m, len(beta_grid)), msg='The log-likelihood has the wrong dimensions')
        self.assertTrue(np.all(np.isfinite(np.asarray(log_likelihood))), msg='The log-likelihood is not finite')


class TestScoreRVLRSFeasibility(unittest.TestCase):

    r'''Which genes the EB likelihood of each study can represent, as seen by `ScoreRVLRS`.

    A study whose prior was fit before its contingency counts were recovered could not be
    checked against them, so the constructor checks it. A study that was checked already
    is not checked again. See `score_fixtures.feasibility_eb` for the infeasible gene.
    '''

    def test_init_checks_a_prior_fit_before_the_contingency_counts(self):

        # fit_simple_eb is allowed before the counts are recovered, and then it has no
        # contingency counts to check against, so the curves would otherwise be handed
        # over with nothing said
        eb, sum_stats = feasibility_eb(run_fit_contingency_counts=False, report_A=False)
        eb.fit_simple_eb(verbose=False)

        # The reported counts arrive after the prior was fit, which is the case the check
        # exists for. They are the ones the fixture would have carried, matched back on
        # the markers because the summary statistics are sorted on construction
        reported = {'INFEASIBLE': 22, 'GENE1': 2, 'GENE2': 1, 'GENE3': 3}
        sum_stats.A = jnp.asarray([reported[m] for m in sum_stats.marker])
        sum_stats.fit_contingency_counts(verbose=False)

        self.assertIsNone(eb.eb_feasible, msg='Feasibility was somehow known before the likelihood was built')

        with contextlib.redirect_stdout(io.StringIO()) as out:
            rvlrs = ScoreRVLRS(eb, verbose=True)

        gene = int(np.nonzero(sum_stats.marker == 'INFEASIBLE')[0][0])
        row = int(np.nonzero(rvlrs.marker == 'INFEASIBLE')[0][0])

        self.assertTrue(eb._eb_feasibility_checked, msg='The likelihood was built without checking feasibility')
        self.assertFalse(bool(eb.eb_feasible[gene]), msg='The impossible gene was reported as representable')
        self.assertFalse(bool(rvlrs.eb_feasible[row]), msg='The impossible gene was not flagged on the likelihood')
        self.assertIn('eb_feasible', out.getvalue(), msg='The user was not warned when the likelihood was built')

    def test_init_does_not_recheck(self):

        eb, _ = feasibility_eb()
        eb.fit_simple_eb(verbose=False)

        # The flag is already set, so the constructor neither runs the check again nor
        # says anything about it a second time
        with (
            mock.patch.object(eb, '_check_eb_feasibility', wraps=eb._check_eb_feasibility) as check,
            contextlib.redirect_stdout(io.StringIO()) as out
        ):
            rvlrs = ScoreRVLRS(eb, verbose=True)

        check.assert_not_called()
        self.assertNotIn('eb_feasible', out.getvalue(), msg='The warning was repeated when the likelihood was built')
        self.assertTrue(np.array_equal(np.asarray(rvlrs.study_eb_feasible[0]), np.asarray(eb.eb_feasible)), msg='The flags of the study did not reach the likelihood')

    def test_init_checks_only_the_studies_that_need_it(self):

        checked, _ = feasibility_eb()
        checked.fit_simple_eb(verbose=False)

        # The chromosomes of the shared genes have to agree with the first study
        unchecked, _ = x_chromosome_eb(chrom=('X', '2', '3', '4'), run_fit_contingency_counts=False, report_A=False)
        unchecked.fit_simple_eb(verbose=False)
        unchecked.sum_stats.fit_contingency_counts(verbose=False)

        with (
            mock.patch.object(checked, '_check_eb_feasibility', wraps=checked._check_eb_feasibility) as check_checked,
            mock.patch.object(unchecked, '_check_eb_feasibility', wraps=unchecked._check_eb_feasibility) as check_unchecked
        ):
            ScoreRVLRS(checked, unchecked, verbose=False)

        check_checked.assert_not_called()
        check_unchecked.assert_called_once_with(verbose=False)

    def test_the_feasibility_check_still_runs_after_the_x_exclusion(self):

        # The chromosome exclusion writes to the same flag, so it must not be mistaken for
        # the check against the contingency counts, which needs them recovered first
        eb, sum_stats = x_chromosome_eb(run_fit_contingency_counts=False, report_A=False)
        eb.fit_simple_eb(verbose=False)
        sum_stats.fit_contingency_counts(verbose=False)

        # A gene whose reported information no assignment of covariate values can produce
        sum_stats.V = sum_stats.V.at[1].set(1 / 0.05**2)

        with contextlib.redirect_stdout(io.StringIO()) as out:
            rvlrs = ScoreRVLRS(eb, verbose=True)

        self.assertIn('assignment of covariate values', out.getvalue(), msg='Feasibility was not checked when the likelihood was built')
        self.assertFalse(bool(eb.eb_feasible[1]), msg='The infeasible gene was not recorded')

        row = int(np.nonzero(rvlrs.marker == sum_stats.marker[1])[0][0])
        x_row = int(np.nonzero(rvlrs.marker == 'XGENE')[0][0])
        self.assertFalse(bool(rvlrs.eb_feasible[row]), msg='The infeasible gene was not flagged on the likelihood')
        self.assertFalse(bool(rvlrs.eb_feasible[x_row]), msg='The X chromosome gene was not flagged on the likelihood')

        # The likelihood carries the flags of the study as they stood after the check
        pos = np.array([int(np.nonzero(rvlrs.marker == marker)[0][0]) for marker in sum_stats.marker])
        self.assertTrue(np.array_equal(np.asarray(rvlrs.eb_feasible)[pos], np.asarray(eb.eb_feasible)), msg='The flags of the study did not reach the likelihood')

    def test_eb_feasible_combines_the_studies(self):

        # The first study cannot represent INFEASIBLE and does not report GENE4. The second
        # reports INFEASIBLE with statistics it can represent, and does not report GENE2
        # or GENE3
        first, _ = feasibility_eb()
        first.fit_simple_eb(verbose=False)

        sum_stats = ScoreSumStats(
            np.array(['INFEASIBLE', 'GENE1', 'GENE4']), np.array(['1', '2', '5']),
            np.array([0.05, 0.1, 0.2]), np.array([0.85, 0.9, 1.0]), np.array([20, 20, 22]),
            n=100_000, A=np.array([2, 2, 2]), verbose=False
        )
        sum_stats.omega_hat = jnp.asarray(0.05)
        sum_stats.sigma2_eta_hat = jnp.asarray(0.1)
        sum_stats.fit_contingency_counts(verbose=False)
        second = ScoreEB(sum_stats)
        second.fit_simple_eb(verbose=False)

        self.assertTrue(bool(jnp.all(second.eb_feasible)), msg='The second study should represent every gene it reports')

        rvlrs = ScoreRVLRS(first, second, verbose=False)

        row = {marker: j for j, marker in enumerate(rvlrs.marker)}
        study_eb_feasible = np.asarray(rvlrs.study_eb_feasible)
        eb_feasible = np.asarray(rvlrs.eb_feasible)

        self.assertEqual(study_eb_feasible.shape, (2, rvlrs.m), msg='The per-study flags should have one row per study')
        self.assertEqual(eb_feasible.shape, (rvlrs.m,), msg='The combined flags should have one entry per gene')

        # Each row is the flags of its study, matched on the markers
        for i, eb in enumerate((first, second)):
            pos = np.array([row[marker] for marker in eb.sum_stats.marker])
            self.assertTrue(np.array_equal(study_eb_feasible[i, pos], np.asarray(eb.eb_feasible)), msg=f'The flags of study {i} are not aligned with its markers')

        # A gene a study does not report is never one that study can represent
        absent = np.asarray(rvlrs.mask) == 0
        self.assertTrue(absent.any(), msg='The fixture should leave some genes out of each study')
        self.assertFalse(study_eb_feasible[absent].any(), msg='A gene a study does not report was flagged as representable there')

        # One study that cannot represent a gene is enough to flag it, and a study that
        # does not report a gene has no say in it
        self.assertFalse(study_eb_feasible[0, row['INFEASIBLE']], msg='The first study should not represent INFEASIBLE')
        self.assertTrue(study_eb_feasible[1, row['INFEASIBLE']], msg='The second study should represent INFEASIBLE')
        self.assertFalse(eb_feasible[row['INFEASIBLE']], msg='A gene one study cannot represent should be flagged')
        for marker in ('GENE1', 'GENE2', 'GENE3', 'GENE4'):
            self.assertTrue(eb_feasible[row[marker]], msg=f'{marker} is representable by every study that reports it, so it should not be flagged')


class TestRefittingThePrior(ScoreTestCase):

    r'''Refitting the prior of a study, and what that does to each curve.

    The zeroth-order curve reads only the local parameters, which `ScoreRVLRS` copies on
    construction, so fitting a prior over the top of another one leaves it untouched. The
    EB curve reads the prior from the `ScoreEB` on every call, so it has to follow it.
    '''

    @classmethod
    def setUpClass(cls):

        # A subsample of the genes, because the EB curve samples the covariate values of
        # every carrier of every gene
        cls.eb, _ = cls.fitted_globals(SUM_STATS.sample(jax.random.PRNGKey(0), 40), inf_R=MAX_MAC)
        cls.sum_stats = cls.eb.sum_stats
        cls.sum_stats.fit_contingency_counts(verbose=False)

        cls.beta_grid = jnp.linspace(-2, 2, 11)
        cls.hmc_options = cov.HMCOptions(num_warmup=20, num_samples=10)
        cls.options = FAST_EB_OPTIONS

        # The simple prior first, then the full one over the top of it, with the
        # likelihood built once in between
        cls.eb.fit_simple_eb(verbose=False)
        cls.simple_sigma_grid = cls.eb.sigma_grid
        cls.rvlrs = ScoreRVLRS(cls.eb, verbose=False)

        cls.zero_before = cls.rvlrs.log_likelihood_zero(cls.beta_grid)
        cls.eb_before, _, _, _, _, _ = cls.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), cls.beta_grid, hmc_options=cls.hmc_options, verbose=False
        )

        cls.converged, _, _ = cls.eb.fit_eb(
            jax.random.PRNGKey(1), batch_size=20, max_epochs=3, options=cls.options, verbose=False
        )

        # The same sampling key as before, so that any change in the curve comes from the
        # prior and not from the sampler
        cls.zero_after = cls.rvlrs.log_likelihood_zero(cls.beta_grid)
        cls.eb_after, _, _, _, _, _ = cls.rvlrs.log_likelihood_eb(
            jax.random.PRNGKey(2), cls.beta_grid, hmc_options=cls.hmc_options, verbose=False
        )

    def test_the_prior_is_replaced(self):

        self.assertTrue(self.converged, msg='The full prior did not converge, so it was never saved')
        self.assertGreater(len(self.eb.sigma_grid), len(self.simple_sigma_grid), msg='The full prior should mix over more scales than the simple prior')
        self.assertEqual(self.eb.eta_prior_hat.upsilon.shape, self.eb.sigma_grid.shape, msg='The mixture weights do not match the grid of scales')

    def test_every_curve_is_finite(self):

        curves = (
            ('zeroth-order curve before the fit', self.zero_before),
            ('zeroth-order curve after the fit', self.zero_after),
            ('EB curve before the fit', self.eb_before),
            ('EB curve after the fit', self.eb_after)
        )

        for name, log_likelihood in curves:
            self.assertEqual(log_likelihood.shape, (self.sum_stats.m, len(self.beta_grid)), msg=f'The {name} has the wrong dimensions')
            self.assertTrue(np.all(np.isfinite(np.asarray(log_likelihood))), msg=f'The {name} is not finite')

    def test_the_zeroth_order_curve_is_unchanged(self):

        # The zeroth-order curve reads nothing that the prior fit writes, so it should
        # come back identical, not merely close
        self.assertTrue(
            np.array_equal(np.asarray(self.zero_before), np.asarray(self.zero_after)),
            msg='Fitting the full prior changed the zeroth-order log-likelihood'
        )

    def test_the_eb_curve_changes(self):

        before = np.asarray(self.eb_before)
        after = np.asarray(self.eb_after)

        self.assertFalse(np.allclose(before, after), msg='Fitting the full prior left the EB log-likelihood unchanged')

        # Only the shape of the curve is ever used, so a change in the normalizing
        # constant alone would not show that the curve responded to the prior
        before = before - before.max(axis=1, keepdims=True)
        after = after - after.max(axis=1, keepdims=True)

        self.assertFalse(np.allclose(before, after), msg='Fitting the full prior only shifted the EB log-likelihood')


class TestMultiStudyInit(unittest.TestCase):

    r'''Merging the summary statistics of several studies onto one set of markers.'''

    @classmethod
    def setUpClass(cls):

        cls.studies = (STUDY_1, STUDY_2)
        cls.ebs = tuple(fitted_study(study) for study in cls.studies)
        cls.sum_stats = tuple(eb.sum_stats for eb in cls.ebs)
        cls.meta = ScoreRVLRS(*cls.ebs, verbose=False)

    def test_init_stores_the_studies(self):

        self.assertEqual(self.meta.n_studies, 2, msg='Number of studies not set correctly')
        self.assertEqual(len(self.meta.ebs), 2, msg='Studies not stored')
        for stored, eb in zip(self.meta.ebs, self.ebs):
            self.assertIs(stored, eb, msg='Studies not stored in the order passed')

    def test_init_takes_the_union_of_the_markers(self):

        self.assertListEqual(sorted(self.meta.marker), ['G1', 'G2', 'G3', 'G4'], msg='Markers should be the union across studies')
        self.assertEqual(self.meta.m, 4, msg='Number of markers not set correctly')

    def test_init_shapes(self):

        shape = (2, 4)
        for attr in PER_STUDY_ATTRS + ('mask',):
            self.assertTupleEqual(getattr(self.meta, attr).shape, shape, msg=f'{attr} should have one row per study')
        for attr in ('marker', 'chrom', 'beta_hat_ivw', 'se_hat_ivw'):
            self.assertTupleEqual(getattr(self.meta, attr).shape, (4,), msg=f'{attr} should be flat across studies')

    def test_init_dtypes(self):

        for attr in ('beta_hat', 'se_hat', 'eta_bar_hat', 'V', 'S', 'beta_hat_ivw', 'se_hat_ivw'):
            self.assertTrue(np.issubdtype(getattr(self.meta, attr).dtype, np.floating), msg=f'{attr} should be floating point')
        for attr in ('R', 'A', 'mask'):
            self.assertTrue(np.issubdtype(getattr(self.meta, attr).dtype, np.integer), msg=f'{attr} should be integer')

    def test_init_sorted_by_combined_effect_size(self):

        self.assertTrue((self.meta.marker == SORTED_MARKER).all(), msg='Markers are not sorted by the combined effect size')
        self.assertTrue(np.all(np.diff(self.meta.beta_hat_ivw) >= 0), msg='The combined effect sizes are not ascending')

    def test_init_combined_estimates(self):

        self.assertTrue(np.allclose(self.meta.beta_hat_ivw, BETA_HAT_IVW), msg='Combined effect sizes not computed correctly')
        self.assertTrue(np.allclose(self.meta.se_hat_ivw, SE_HAT_IVW), msg='Combined standard errors not computed correctly')

    def test_init_mask(self):

        self.assertTrue((np.asarray(self.meta.mask) == MASK).all(), msg='The mask should flag the markers each study reports')

    def test_init_aligns_each_study(self):

        idx = {marker: j for j, marker in enumerate(self.meta.marker)}
        for i, study in enumerate(self.studies):
            pos = np.array([idx[marker] for marker in study['marker']])
            expected = dict(study, V=1 / study['se_hat']**2, S=study['beta_hat'] / study['se_hat']**2)
            for attr in PER_STUDY_ATTRS:
                self.assertTrue(
                    np.allclose(np.asarray(getattr(self.meta, attr))[i, pos], expected[attr]),
                    msg=f'{attr} of study {i} not aligned with its markers'
                )

    def test_init_fills_absent_markers_with_zeros(self):

        absent = np.asarray(self.meta.mask) == 0
        for attr in PER_STUDY_ATTRS:
            self.assertTrue((np.asarray(getattr(self.meta, attr))[absent] == 0).all(), msg=f'{attr} should be zero where a study has no marker')

    def test_init_merges_the_chromosomes(self):

        # G1 and G4 are each reported by one study only, so the merged chromosomes have to
        # be drawn from both, and the two-character codes must not be truncated
        self.assertTrue((self.meta.chrom == SORTED_CHROM).all(), msg='Chromosomes not merged across studies')

    def test_init_single_study(self):

        meta = ScoreRVLRS(self.ebs[0], verbose=False)

        self.assertEqual(meta.n_studies, 1, msg='Number of studies not set correctly')
        self.assertEqual(meta.m, self.sum_stats[0].m, msg='A single study should keep its own number of markers')
        self.assertTrue((meta.marker == self.sum_stats[0].marker).all(), msg='A single study should keep its own order')
        self.assertTrue(np.allclose(meta.beta_hat_ivw, self.sum_stats[0].beta_hat), msg='The combined estimate of one study is its own')
        self.assertTrue(np.allclose(meta.se_hat_ivw, self.sum_stats[0].se_hat), msg='The combined error of one study is its own')
        self.assertTrue((np.asarray(meta.mask) == 1).all(), msg='A single study reports every marker')

    def test_init_does_not_mutate_the_studies(self):

        marker = self.sum_stats[1].marker.copy()
        chrom = self.sum_stats[1].chrom.copy()
        beta_hat = np.asarray(self.sum_stats[1].beta_hat).copy()

        ScoreRVLRS(*self.ebs, verbose=False)

        self.assertTrue((self.sum_stats[1].marker == marker).all(), msg='Markers were mutated in place')
        self.assertTrue((self.sum_stats[1].chrom == chrom).all(), msg='Chromosomes were mutated in place')
        self.assertTrue(np.allclose(self.sum_stats[1].beta_hat, beta_hat), msg='Effect sizes were mutated in place')

    def test_init_rounds_float_counts(self):

        # Counts that arrive as floats, a hair off the integers they stand for, have to land
        # on those integers rather than be truncated below them
        A = STUDY_2['A'] + np.array([-1E-9, 1E-9, -1E-9])
        R = STUDY_2['R'] + np.array([1E-9, -1E-9, 1E-9])
        rvlrs = ScoreRVLRS(self.ebs[0], fitted_study(dict(STUDY_2, A=A, R=R)), verbose=False)

        self.assertTrue(np.array_equal(np.asarray(rvlrs.A), np.asarray(self.meta.A)), msg='Float contingency counts should be rounded onto the integers')
        self.assertTrue(np.array_equal(np.asarray(rvlrs.R), np.asarray(self.meta.R)), msg='Float carrier counts should be rounded onto the integers')
        self.assertTrue(np.issubdtype(rvlrs.A.dtype, np.integer), msg='The contingency counts should be integers')

    def test_init_conflicting_chromosomes_raise(self):

        conflicting = fitted_study(dict(STUDY_2, chrom=np.array(['3', 'X', '22'])))

        with self.assertRaises(ValueError, msg='A marker on two chromosomes should raise') as raised:
            ScoreRVLRS(self.ebs[0], conflicting, verbose=False)

        self.assertIn('G2', str(raised.exception), msg='The error should name a conflicting marker')

    def test_names_default_to_numbers_from_one(self):

        self.assertTupleEqual(self.meta.names, ('1', '2'), msg='Studies should be numbered from 1 by default')

    def test_names_are_stored_as_strings(self):

        meta = ScoreRVLRS(*self.ebs, names=['cohort_a', 7], verbose=False)

        self.assertTupleEqual(meta.names, ('cohort_a', '7'), msg='Names should be stored as strings, in order')

    def test_names_of_the_wrong_length_raise(self):

        with self.assertRaises(ValueError, msg='One name for two studies should raise'):
            ScoreRVLRS(*self.ebs, names=['cohort_a'], verbose=False)

    def test_names_that_repeat_raise(self):

        # 1 and '1' become the same suffix once converted to strings
        with self.assertRaises(ValueError, msg='Names that collide as strings should raise'):
            ScoreRVLRS(*self.ebs, names=[1, '1'], verbose=False)

    def test_df_columns(self):

        per_study = ['beta_hat', 'se_hat', 'S', 'V', 'R', 'A', 'eta_bar_hat', 'z', 'eb_feasible']
        expected = ['marker', 'chrom', 'beta_hat_ivw', 'se_hat_ivw', 'z_ivw', 'n_reporting', 'eb_feasible']
        for name in ('1', '2'):
            expected += [f'{column}_{name}' for column in per_study]

        self.assertListEqual(list(self.meta.df.columns), expected, msg='Data frame columns are incorrect')

    def test_df_columns_use_the_names(self):

        df = ScoreRVLRS(*self.ebs, names=['cohort_a', 'cohort_b'], verbose=False).df

        self.assertIn('beta_hat_cohort_a', df.columns, msg='The first study should be suffixed with its name')
        self.assertIn('eb_feasible_cohort_b', df.columns, msg='The second study should be suffixed with its name')
        self.assertNotIn('beta_hat_1', df.columns, msg='Numbers should not be used when names are given')

    def test_df_rows_follow_the_marker_order(self):

        df = self.meta.df

        self.assertListEqual(list(df.index), list(range(self.meta.m)), msg='The index should be the position of each gene')
        self.assertTrue((df.marker.values == SORTED_MARKER).all(), msg='Rows should follow the combined effect size order')
        self.assertTrue((df.chrom.values == SORTED_CHROM).all(), msg='Chromosomes not carried into the data frame')

    def test_df_combined_columns(self):

        df = self.meta.df

        self.assertTrue(np.allclose(df.beta_hat_ivw, BETA_HAT_IVW), msg='Combined effect sizes incorrect')
        self.assertTrue(np.allclose(df.se_hat_ivw, SE_HAT_IVW), msg='Combined standard errors incorrect')
        self.assertTrue(np.allclose(df.z_ivw, BETA_HAT_IVW / SE_HAT_IVW), msg='Combined z scores incorrect')
        self.assertListEqual(list(df.n_reporting), list(MASK.sum(axis=0)), msg='Number of reporting studies incorrect')
        self.assertTrue((df.eb_feasible.values == np.asarray(self.meta.eb_feasible)).all(), msg='Combined feasibility incorrect')

    def test_df_per_study_columns(self):

        df = self.meta.df

        for i, name in enumerate(('1', '2')):
            reported = MASK[i] == 1
            for attr in PER_STUDY_ATTRS:
                self.assertTrue(
                    np.allclose(df[f'{attr}_{name}'].to_numpy(dtype=float)[reported], np.asarray(getattr(self.meta, attr))[i, reported]),
                    msg=f'{attr} of study {name} not carried into the data frame'
                )
            # An unreported gene is zero in both, so only the reported ones can be divided
            z = np.asarray(self.meta.beta_hat)[i, reported] / np.asarray(self.meta.se_hat)[i, reported]
            self.assertTrue(np.allclose(df[f'z_{name}'].to_numpy(dtype=float)[reported], z), msg=f'z scores of study {name} incorrect')
            self.assertTrue(
                (df[f'eb_feasible_{name}'][reported].to_numpy(dtype=bool) ==np.asarray(self.meta.study_eb_feasible)[i, reported]).all(),
                msg=f'Feasibility of study {name} incorrect'
            )

    def test_df_leaves_unreported_genes_missing(self):

        df = self.meta.df

        for i, name in enumerate(('1', '2')):
            absent = MASK[i] == 0
            for column in ('beta_hat', 'se_hat', 'S', 'V', 'R', 'A', 'eta_bar_hat', 'z', 'eb_feasible'):
                values = df[f'{column}_{name}']
                self.assertTrue(values[absent].isna().all(), msg=f'{column} of study {name} should be missing where it does not report a gene')
                self.assertFalse(values[~absent].isna().any(), msg=f'{column} of study {name} should be present where it reports a gene')

    def test_df_dtypes(self):

        df = self.meta.df

        self.assertEqual(df['R_1'].dtype, 'Int64', msg='Carrier counts should be nullable integers')
        self.assertEqual(df['A_2'].dtype, 'Int64', msg='Contingency counts should be nullable integers')
        self.assertEqual(df['eb_feasible_1'].dtype, 'boolean', msg='Per-study feasibility should be a nullable boolean')
        self.assertEqual(df['eb_feasible'].dtype, bool, msg='Combined feasibility should be boolean')
        self.assertEqual(df['beta_hat_1'].dtype, np.float64, msg='Effect sizes should be floating point')

    def test_df_single_study_columns(self):

        df = ScoreRVLRS(self.ebs[0], names=['cohort_a'], verbose=False).df

        expected = ['marker', 'chrom', 'beta_hat', 'se_hat', 'S', 'V', 'R', 'A', 'eta_bar_hat', 'z', 'eb_feasible']
        self.assertListEqual(list(df.columns), expected, msg='A single study should have unsuffixed columns and no combined columns')

    def test_df_single_study_values(self):

        meta = ScoreRVLRS(self.ebs[0], verbose=False)
        df = meta.df

        for attr in PER_STUDY_ATTRS:
            self.assertTrue(np.allclose(df[attr], np.asarray(getattr(meta, attr))[0]), msg=f'{attr} not carried into the data frame')
        self.assertTrue(np.allclose(df.beta_hat, np.asarray(meta.beta_hat_ivw)), msg='The combined estimate of one study is its own')
        self.assertTrue(np.allclose(df.z, np.asarray(meta.beta_hat_ivw / meta.se_hat_ivw)), msg='The combined z score of one study is its own')
        self.assertTrue((df.eb_feasible.values == np.asarray(meta.eb_feasible)).all(), msg='Feasibility incorrect')
        self.assertFalse(df.isna().any().any(), msg='A single study should have no missing entries')
        self.assertEqual(df['eb_feasible'].dtype, bool, msg='Feasibility should be a plain boolean')
        self.assertTrue(np.issubdtype(df['R'].dtype, np.integer), msg='Carrier counts should be plain integers')

    def test_init_without_contingency_counts_raises(self):

        for attr in ('A', 'eta_bar_hat'):
            unfitted = copy.copy(self.ebs[1])
            unfitted.sum_stats = copy.copy(self.sum_stats[1])
            setattr(unfitted.sum_stats, attr, None)
            with self.assertRaises(RuntimeError, msg=f'A study without {attr} should raise'):
                ScoreRVLRS(self.ebs[0], unfitted, verbose=False)

    def test_init_without_eb_prior_raises(self):

        for attr in ('sigma_grid', 'eta_prior_hat'):
            unfitted = copy.copy(self.ebs[1])
            setattr(unfitted, attr, None)
            with self.assertRaises(RuntimeError, msg=f'A study without {attr} should raise'):
                ScoreRVLRS(self.ebs[0], unfitted, verbose=False)

    def test_init_unfit_study_raises(self):

        # A study straight from its summary statistics, with no prior fit at all
        with self.assertRaises(RuntimeError, msg='A study without an EB prior should raise'):
            ScoreRVLRS(self.ebs[0], ScoreEB(ScoreSumStats(**STUDY_2, verbose=False)), verbose=False)


class TestMultiStudyInitRandom(unittest.TestCase):

    r'''The same alignment on three larger studies with partially overlapping markers.'''

    @classmethod
    def setUpClass(cls):

        generator = np.random.default_rng(42)

        m = 300
        universe = np.array([f'MARKER{j:03d}' for j in range(m)])
        universe_chrom = np.array([str(1 + j % 22) if j % 23 else 'X' for j in range(m)])

        cls.studies = []
        for _ in range(3):
            keep = np.sort(generator.choice(m, size=200, replace=False))
            cls.studies.append({
                'marker': universe[keep],
                'chrom': universe_chrom[keep],
                'beta_hat': generator.normal(size=keep.size),
                'se_hat': generator.uniform(0.1, 2.0, size=keep.size),
                'R': generator.integers(5, 31, size=keep.size),
                'n': 10_000,
                'A': generator.integers(0, 5, size=keep.size),
                'eta_bar_hat': generator.normal(size=keep.size)
            })

        cls.ebs = tuple(fitted_study(study) for study in cls.studies)
        cls.sum_stats = tuple(eb.sum_stats for eb in cls.ebs)
        cls.meta = ScoreRVLRS(*cls.ebs, verbose=False)
        cls.universe = universe
        cls.universe_chrom = universe_chrom

    def test_init_takes_the_union_of_the_markers(self):

        union = np.unique(np.concatenate([study['marker'] for study in self.studies]))

        self.assertTrue((np.sort(self.meta.marker) == union).all(), msg='Markers should be the union across studies')
        self.assertEqual(len(np.unique(self.meta.marker)), self.meta.marker.size, msg='Markers should not repeat')
        self.assertEqual(self.meta.m, union.size, msg='Number of markers not set correctly')

    def test_init_aligns_each_study(self):

        idx = {marker: j for j, marker in enumerate(self.meta.marker)}
        mask = np.asarray(self.meta.mask)
        for i, study in enumerate(self.studies):
            pos = np.array([idx[marker] for marker in study['marker']])
            self.assertTrue((mask[i].astype(bool) == np.isin(self.meta.marker, study['marker'])).all(), msg=f'Mask of study {i} not set correctly')
            for attr in ('beta_hat', 'se_hat', 'R', 'A', 'eta_bar_hat'):
                self.assertTrue(
                    np.allclose(np.asarray(getattr(self.meta, attr))[i, pos], study[attr]),
                    msg=f'{attr} of study {i} not aligned with its markers'
                )

    def test_init_merges_the_chromosomes(self):

        expected = dict(zip(self.universe, self.universe_chrom))

        self.assertTrue(all(c == expected[m] for m, c in zip(self.meta.marker, self.meta.chrom)), msg='Chromosomes not merged across studies')

    def test_init_combined_estimates(self):

        mask = np.asarray(self.meta.mask).astype(bool)
        beta_hat = np.asarray(self.meta.beta_hat)
        se_hat = np.asarray(self.meta.se_hat)

        weight = np.zeros_like(se_hat)
        weight[mask] = 1 / se_hat[mask]**2
        beta_hat_ivw = (weight * beta_hat).sum(axis=0) / weight.sum(axis=0)
        se_hat_ivw = 1 / np.sqrt(weight.sum(axis=0))

        self.assertTrue(np.allclose(self.meta.beta_hat_ivw, beta_hat_ivw), msg='Combined effect sizes not computed correctly')
        self.assertTrue(np.allclose(self.meta.se_hat_ivw, se_hat_ivw), msg='Combined standard errors not computed correctly')
        self.assertTrue(np.all(np.diff(self.meta.beta_hat_ivw) >= 0), msg='The combined effect sizes are not ascending')


class TestMultiStudyLogLikelihoodRSS(unittest.TestCase):

    r'''The RSS log-likelihood of the inverse-variance-weighted estimates.'''

    @classmethod
    def setUpClass(cls):

        cls.ebs = tuple(fitted_study(study) for study in (STUDY_1, STUDY_2))
        cls.sum_stats = tuple(eb.sum_stats for eb in cls.ebs)
        cls.meta = ScoreRVLRS(*cls.ebs, verbose=False)
        cls.beta_grid = jnp.linspace(-3, 3, 61)

    def test_log_likelihood_rss(self):

        log_likelihood = self.meta.log_likelihood_rss(self.beta_grid)

        self.assertEqual(log_likelihood.shape, (self.meta.m, len(self.beta_grid)), msg='The log-likelihood has the wrong dimensions')
        self.assertTrue(jnp.all(jnp.isfinite(log_likelihood)), msg='The log-likelihood is not finite')

    def test_log_likelihood_rss_values(self):

        log_likelihood = self.meta.log_likelihood_rss(self.beta_grid)
        expected = sp.stats.norm.logpdf(BETA_HAT_IVW[:, None], loc=np.asarray(self.beta_grid)[None, :], scale=SE_HAT_IVW[:, None])

        self.assertTrue(np.allclose(log_likelihood, expected), msg='The log-likelihood does not match the combined estimates')

    def test_log_likelihood_rss_at_a_single_point(self):

        log_likelihood = self.meta.log_likelihood_rss(jnp.array([0.0]))

        self.assertEqual(log_likelihood.shape, (self.meta.m, 1), msg='The log-likelihood has the wrong dimensions')
        self.assertTrue(jnp.all(jnp.isfinite(log_likelihood)), msg='The log-likelihood is not finite')

    def test_log_likelihood_rss_is_the_sum_over_studies(self):

        # A product of normal likelihoods in the same effect is a normal likelihood around
        # the inverse-variance-weighted estimate, so the two differ only by a constant in beta
        log_likelihood = np.asarray(self.meta.log_likelihood_rss(self.beta_grid))

        mask = np.asarray(self.meta.mask).astype(bool)
        beta_hat = np.asarray(self.meta.beta_hat)
        se_hat = np.asarray(self.meta.se_hat)
        grid = np.asarray(self.beta_grid)

        summed = np.zeros_like(log_likelihood)
        for i in range(self.meta.n_studies):
            per_study = sp.stats.norm.logpdf(beta_hat[i, mask[i], None], loc=grid[None, :], scale=se_hat[i, mask[i], None])
            summed[mask[i]] += per_study

        difference = log_likelihood - summed
        self.assertTrue(np.allclose(difference, difference[:, :1]), msg='The log-likelihood should match the summed study likelihoods up to a constant')

    def test_log_likelihood_rss_peaks_at_the_combined_effect(self):

        # A grid that contains every combined estimate, so the maximum falls on a grid point
        beta_grid = jnp.linspace(-1, 1, 201)
        log_likelihood = self.meta.log_likelihood_rss(beta_grid)
        peak = np.asarray(beta_grid)[np.argmax(log_likelihood, axis=1)]

        self.assertTrue(np.allclose(peak, BETA_HAT_IVW), msg='The log-likelihood should peak at the combined effect size')

    def test_log_likelihood_rss_single_study(self):

        # With one study, the combined estimates are that study's own estimates
        meta = ScoreRVLRS(self.ebs[0], verbose=False)
        log_likelihood = meta.log_likelihood_rss(self.beta_grid)
        expected = sp.stats.norm.logpdf(
            np.asarray(self.sum_stats[0].beta_hat)[:, None],
            loc=np.asarray(self.beta_grid)[None, :],
            scale=np.asarray(self.sum_stats[0].se_hat)[:, None]
        )

        self.assertTrue(np.allclose(log_likelihood, expected), msg='The log-likelihood of one study should be its own RSS log-likelihood')

    def test_log_likelihood_rss_gene_mask(self):

        full = np.asarray(self.meta.log_likelihood_rss(self.beta_grid))

        indices = jnp.array([3, 0, 2])
        masked = self.meta.log_likelihood_rss(self.beta_grid, gene_mask=indices)

        self.assertEqual(masked.shape, (len(indices), len(self.beta_grid)), msg='The masked log-likelihood has the wrong dimensions')
        self.assertTrue(np.allclose(masked, full[[3, 0, 2]]), msg='The gene mask does not select the requested genes')

    def test_log_likelihood_rss_boolean_gene_mask(self):

        full = np.asarray(self.meta.log_likelihood_rss(self.beta_grid))

        gene_mask = np.zeros(self.meta.m, dtype=bool)
        gene_mask[[1, 3]] = True
        masked = self.meta.log_likelihood_rss(self.beta_grid, gene_mask=jnp.array(gene_mask))

        self.assertTrue(np.allclose(masked, full[gene_mask]), msg='The boolean gene mask does not select the requested genes')

    def test_log_likelihood_rss_inference_values(self):

        # The test and interval are those of the combined estimates worked by hand
        alpha = 0.05
        _, (log_p_values, beta_lb, beta_ub) = self.meta.log_likelihood_rss(self.beta_grid, inference=True, alpha=alpha)

        crit = sp.stats.norm.isf(alpha / 2)

        self.assertTrue(np.allclose(np.exp(np.asarray(log_p_values)), 2 * sp.stats.norm.sf(np.abs(BETA_HAT_IVW / SE_HAT_IVW))), msg='The p-values do not match the combined estimates')
        self.assertTrue(np.allclose(np.asarray(beta_lb), BETA_HAT_IVW - crit * SE_HAT_IVW), msg='The lower bounds do not match the combined estimates')
        self.assertTrue(np.allclose(np.asarray(beta_ub), BETA_HAT_IVW + crit * SE_HAT_IVW), msg='The upper bounds do not match the combined estimates')

    def test_log_likelihood_rss_single_study_inference(self):

        # With one study, the test and interval are those of that study's own estimates
        meta = ScoreRVLRS(self.ebs[0], verbose=False)
        _, (log_p_values, beta_lb, beta_ub) = meta.log_likelihood_rss(self.beta_grid, inference=True)

        beta_hat, se_hat = np.asarray(self.sum_stats[0].beta_hat), np.asarray(self.sum_stats[0].se_hat)
        crit = sp.stats.norm.isf(0.025)

        self.assertTrue(np.allclose(np.exp(np.asarray(log_p_values)), 2 * sp.stats.norm.sf(np.abs(beta_hat / se_hat))), msg='The p-values of one study should be its own Wald test')
        self.assertTrue(np.allclose(np.c_[beta_lb, beta_ub], np.c_[beta_hat - crit * se_hat, beta_hat + crit * se_hat]), msg='The interval of one study should be its own Wald interval')


class TestMultiStudyLogLikelihoodZero(unittest.TestCase):

    r'''The zeroth-order log-likelihood, summed over the studies that report each gene.'''

    @classmethod
    def setUpClass(cls):

        cls.ebs = tuple(fitted_study(study) for study in (STUDY_1, STUDY_2))
        cls.sum_stats = tuple(eb.sum_stats for eb in cls.ebs)
        cls.meta = ScoreRVLRS(*cls.ebs, verbose=False)
        cls.beta_grid = jnp.linspace(-3, 3, 61)

    def summed_over_studies(self, beta_grid):

        # The single-study likelihood of every study, added onto the merged markers
        expected = np.zeros((self.meta.m, len(beta_grid)))
        idx = {marker: j for j, marker in enumerate(self.meta.marker)}
        for eb in self.ebs:
            single = ScoreRVLRS(eb, verbose=False)
            pos = np.array([idx[marker] for marker in single.marker])
            expected[pos] += np.asarray(single.log_likelihood_zero(beta_grid))

        return expected

    def test_log_likelihood_zero(self):

        log_likelihood = self.meta.log_likelihood_zero(self.beta_grid)

        self.assertEqual(log_likelihood.shape, (self.meta.m, len(self.beta_grid)), msg='The log-likelihood has the wrong dimensions')
        self.assertTrue(jnp.all(jnp.isfinite(log_likelihood)), msg='The log-likelihood is not finite')

    def test_log_likelihood_zero_at_a_single_point(self):

        log_likelihood = self.meta.log_likelihood_zero(jnp.array([0.0]))

        self.assertEqual(log_likelihood.shape, (self.meta.m, 1), msg='The log-likelihood has the wrong dimensions')
        self.assertTrue(jnp.all(jnp.isfinite(log_likelihood)), msg='The log-likelihood is not finite')

    def test_log_likelihood_zero_is_the_sum_over_studies(self):

        log_likelihood = self.meta.log_likelihood_zero(self.beta_grid)

        self.assertTrue(np.allclose(log_likelihood, self.summed_over_studies(self.beta_grid)), msg='The log-likelihood should be the sum of the single-study likelihoods')

    def test_log_likelihood_zero_grid_as_long_as_the_genes(self):

        # A grid with one point per gene would let a gene-wise array broadcast along the
        # grid instead, which runs without error but mixes up the genes
        beta_grid = jnp.linspace(-1, 1, self.meta.m)
        log_likelihood = self.meta.log_likelihood_zero(beta_grid)

        self.assertTrue(np.allclose(log_likelihood, self.summed_over_studies(beta_grid)), msg='The log-likelihood should be the sum of the single-study likelihoods')

    def test_log_likelihood_zero_values(self):

        # G1 is reported by the first study only, so its curve is that study's alone
        log_likelihood = np.asarray(self.meta.log_likelihood_zero(self.beta_grid))
        grid = np.asarray(self.beta_grid)
        expected = 1 * grid - 10 * np.logaddexp(0, grid - 0.1)

        self.assertTrue(np.allclose(log_likelihood[self.meta.marker == 'G1'][0], expected), msg='The log-likelihood of a gene in one study is not that study\'s')

        # G2 is reported by both
        expected = (2 * grid - 20 * np.logaddexp(0, grid - 0.2)) + (4 * grid - 40 * np.logaddexp(0, grid + 0.4))

        self.assertTrue(np.allclose(log_likelihood[self.meta.marker == 'G2'][0], expected), msg='The log-likelihood of a gene in two studies is not their sum')

    def test_log_likelihood_zero_single_study(self):

        # With one study the curve is that study's closed form, in the order of its
        # summary statistics
        meta = ScoreRVLRS(self.ebs[0], verbose=False)
        log_likelihood = meta.log_likelihood_zero(self.beta_grid)

        sum_stats = self.sum_stats[0]
        grid = np.asarray(self.beta_grid)[None, :]
        expected = (
            np.asarray(sum_stats.A)[:, None] * grid
            - np.asarray(sum_stats.R)[:, None] * np.logaddexp(0, grid + np.asarray(sum_stats.eta_bar_hat)[:, None])
        )

        self.assertTrue(np.allclose(log_likelihood, expected), msg='The log-likelihood of one study should be its own')

    def test_log_likelihood_zero_gene_mask(self):

        full = np.asarray(self.meta.log_likelihood_zero(self.beta_grid))

        indices = jnp.array([3, 0, 2])
        masked = self.meta.log_likelihood_zero(self.beta_grid, gene_mask=indices)

        self.assertEqual(masked.shape, (len(indices), len(self.beta_grid)), msg='The masked log-likelihood has the wrong dimensions')
        self.assertTrue(np.allclose(masked, full[[3, 0, 2]]), msg='The gene mask does not select the requested genes')

    def test_log_likelihood_zero_boolean_gene_mask(self):

        full = np.asarray(self.meta.log_likelihood_zero(self.beta_grid))

        gene_mask = np.zeros(self.meta.m, dtype=bool)
        gene_mask[[1, 3]] = True
        masked = self.meta.log_likelihood_zero(self.beta_grid, gene_mask=jnp.array(gene_mask))

        self.assertEqual(masked.shape, (2, len(self.beta_grid)), msg='The masked log-likelihood has the wrong dimensions')
        self.assertTrue(np.allclose(masked, full[gene_mask]), msg='The boolean gene mask does not select the requested genes')


class TestMultiStudyLogLikelihoodEB(unittest.TestCase):

    r'''The EB log-likelihood, summed over the studies that report each gene.

    Each call samples the covariate values by HMC and compiles for every stratum, so every
    curve the tests need is computed once here. In the fixture, G1 is the only gene in its
    stratum and is reported by the first study alone, so it catches a stratum whose genes
    are indexed against the wrong batch.
    '''

    @classmethod
    def setUpClass(cls):

        cls.ebs = tuple(fitted_study(study) for study in (STUDY_1, STUDY_2))
        cls.sum_stats = tuple(eb.sum_stats for eb in cls.ebs)
        cls.meta = ScoreRVLRS(*cls.ebs, verbose=False)

        cls.beta_grid = jnp.linspace(-2, 2, 21)
        cls.hmc_options = HMCOptions(num_warmup=100, num_samples=300)
        cls.key = jax.random.key(0)

        def log_likelihood(analysis, key=cls.key, **kwargs):
            return np.asarray(analysis.log_likelihood_eb(key, cls.beta_grid, hmc_options=cls.hmc_options, verbose=False, **kwargs)[0])

        cls.ell, *cls.inference, cls.summary, cls.diagnostics = cls.meta.log_likelihood_eb(
            cls.key, cls.beta_grid, hmc_options=cls.hmc_options, return_diagnostics=True, verbose=False
        )
        cls.ell = np.asarray(cls.ell)
        cls.inference = [np.asarray(x) for x in cls.inference]
        cls.default_output = cls.meta.log_likelihood_eb(cls.key, cls.beta_grid, hmc_options=cls.hmc_options, verbose=False)
        cls.ell_repeat = np.asarray(cls.default_output[0])
        cls.ell_other_key = log_likelihood(cls.meta, key=jax.random.key(1))

        cls.ell_index = log_likelihood(cls.meta, gene_mask=jnp.array([0, 3]))
        cls.ell_boolean = log_likelihood(cls.meta, gene_mask=jnp.array([True, False, False, True]))

        cls.single = ScoreRVLRS(cls.ebs[0], verbose=False)
        cls.ell_single, *cls.inference_single, cls.summary_single, cls.diagnostics_single = cls.single.log_likelihood_eb(
            cls.key, cls.beta_grid, hmc_options=cls.hmc_options, return_diagnostics=True, verbose=False
        )
        cls.ell_single = np.asarray(cls.ell_single)
        cls.inference_single = [np.asarray(x) for x in cls.inference_single]
        cls.ell_duplicate = log_likelihood(ScoreRVLRS(cls.ebs[0], cls.ebs[0], verbose=False))

        # The single-study curves of every study, added onto the merged markers
        cls.ell_summed = np.zeros_like(cls.ell)
        idx = {marker: j for j, marker in enumerate(cls.meta.marker)}
        for i, eb in enumerate(cls.ebs):
            single = ScoreRVLRS(eb, verbose=False)
            pos = np.array([idx[marker] for marker in single.marker])
            cls.ell_summed[pos] += log_likelihood(single, key=jax.random.key(100 + i))

    @staticmethod
    def pooled_draws(diagnostics, gene):

        r'''The draws of every study that reports a gene, side by side, one row per draw.

        Draw `b` of each study is paired with draw `b` of the others, and the carriers are
        concatenated in study order.
        '''

        parts = []
        for study_diagnostics in diagnostics:
            rows = np.flatnonzero(np.asarray(study_diagnostics.gene_mask) == gene)
            if rows.size > 0:
                draws = np.asarray(study_diagnostics.eta_samples_for_gene(int(rows[0])))
                parts.append(draws.reshape(-1, draws.shape[-1]))

        return np.concatenate(parts, axis=-1)

    @classmethod
    def rebuilt_inference(cls, rvlrs, diagnostics, alpha=0.05):

        r'''The p-values and intervals of every gene, rebuilt from the draws of every study.

        Given one pooled draw, the cases of every study together are Poisson binomial over
        the carriers of all of them. The p-values average over the draws, and the interval
        inverts the averaged tails.
        '''

        A_meta = np.asarray((rvlrs.A * rvlrs.mask).sum(axis=0))

        expected = []
        for gene in range(rvlrs.m):

            eta = jnp.asarray(cls.pooled_draws(diagnostics, gene))
            A = jnp.asarray(A_meta[gene])

            log_pmf = jax.vmap(log_poisson_binomial_pmf)(jsp.special.expit(eta))
            lpv = jsp.special.logsumexp(log_p_value(log_pmf, A)) - np.log(eta.shape[0])
            lpv_mid = jsp.special.logsumexp(log_mid_p_value(log_pmf, A)) - np.log(eta.shape[0])
            beta_lb, beta_ub = pb_pivot_ci(eta, A, eta.shape[-1], alpha)

            expected.append([float(lpv), float(lpv_mid), float(beta_lb), float(beta_ub)])

        return np.array(expected).T

    def test_log_likelihood_eb(self):

        self.assertEqual(self.ell.shape, (self.meta.m, len(self.beta_grid)), msg='The log-likelihood has the wrong dimensions')
        self.assertTrue(np.all(np.isfinite(self.ell)), msg='The log-likelihood is not finite')

    def test_log_likelihood_eb_genes_in_one_study(self):

        # A gene a study does not report adds nothing from that study, rather than a NaN
        # or a dropped row
        for marker in ('G1', 'G4'):
            row = self.ell[self.meta.marker == marker][0]
            self.assertTrue(np.all(np.isfinite(row)), msg=f'The log-likelihood of {marker} is not finite')
            self.assertGreater(np.ptp(row), 0, msg=f'The log-likelihood of {marker} is flat, so its study was dropped')

    def test_log_likelihood_eb_single_study(self):

        # The curve of one study is the average over its draws of the likelihood given the
        # covariate values of every carrier, so it can be rebuilt from those draws
        grid = np.asarray(self.beta_grid)
        diagnostics = self.diagnostics_single

        for k in range(diagnostics.n_genes):

            gene = int(diagnostics.gene_mask[k])
            draws = np.asarray(diagnostics.eta_samples_for_gene(k)).reshape(-1, int(diagnostics.R[k]))
            A = float(self.single.A[0, gene])

            per_draw = A * grid[None, :] - np.logaddexp(0, grid[None, :, None] + draws[:, None, :]).sum(axis=-1)

            self.assertTrue(np.allclose(self.ell_single[gene], per_draw.mean(axis=0)), msg=f'The log-likelihood of {self.single.marker[gene]} is not the average over its draws')

    def test_log_likelihood_eb_is_the_sum_over_studies(self):

        # The two are drawn with different keys, so they agree only up to Monte Carlo
        # error. The curves are compared relative to beta = 0, and the tolerance is a
        # fraction of the range of each curve.
        centre = np.argmin(np.abs(np.asarray(self.beta_grid)))
        difference = (self.ell - self.ell[:, [centre]]) - (self.ell_summed - self.ell_summed[:, [centre]])
        scale = np.ptp(self.ell_summed, axis=1)

        self.assertTrue(np.all(np.abs(difference).max(axis=1) < 0.1 * scale), msg='The log-likelihood should match the summed single-study likelihoods')

    def test_log_likelihood_eb_studies_draw_their_own_samples(self):

        # The same study twice would give exactly twice its own curve if both copies were
        # sampled with the same keys
        self.assertFalse(np.allclose(self.ell_duplicate, 2 * self.ell_single), msg='Every study should be sampled with its own keys')

    def test_log_likelihood_eb_is_reproducible(self):

        self.assertTrue(np.array_equal(self.ell, self.ell_repeat), msg='The same key should give the same log-likelihood')
        self.assertFalse(np.array_equal(self.ell, self.ell_other_key), msg='A different key should give a different draw')

    def test_log_likelihood_eb_gene_mask(self):

        self.assertEqual(self.ell_index.shape, (2, len(self.beta_grid)), msg='The masked log-likelihood has the wrong dimensions')
        self.assertTrue(np.all(np.isfinite(self.ell_index)), msg='The masked log-likelihood is not finite')

    def test_log_likelihood_eb_boolean_gene_mask(self):

        # A boolean mask is turned into the indices it selects, so with the same key the
        # two masks draw the same samples
        self.assertTrue(np.array_equal(self.ell_boolean, self.ell_index), msg='A boolean mask should match the indices it selects')

    def test_log_likelihood_eb_default_return(self):

        # The draws are only kept on request, but the summary is always returned
        self.assertEqual(len(self.default_output), 6, msg='The default call should return the curve, the inference, and the summary')
        self.assertTrue(np.allclose(self.default_output[0], self.ell), msg='Asking for diagnostics should not change the curve')

    def test_log_likelihood_eb_summary(self):

        mask = np.asarray(self.meta.mask).astype(bool)
        for field in self.summary._fields:
            value = np.asarray(getattr(self.summary, field))
            self.assertTupleEqual(value.shape, (self.meta.n_studies, self.meta.m), msg=f'summary.{field} should have one row per study')
            self.assertTrue((np.isnan(value) == ~mask).all(), msg=f'summary.{field} should be NaN exactly where a study has no gene')

    def test_log_likelihood_eb_diagnostics(self):

        self.assertEqual(len(self.diagnostics), self.meta.n_studies, msg='There should be one set of diagnostics per study')
        for i, (diagnostics, sum_stats) in enumerate(zip(self.diagnostics, self.sum_stats)):
            genes = np.asarray(diagnostics.gene_mask)
            self.assertListEqual(sorted(self.meta.marker[genes]), sorted(sum_stats.marker), msg=f'Diagnostics of study {i} should cover the genes it reports')
            self.assertTrue(np.array_equal(diagnostics.R, np.asarray(self.meta.R)[i, genes]), msg=f'Carrier counts of study {i} not aligned with its genes')
            self.assertTrue(np.allclose(diagnostics.accept_prob.mean(axis=(-2, -1)), np.asarray(self.summary.accept_prob)[i, genes]), msg=f'Diagnostics of study {i} disagree with the summary')
            for k in range(diagnostics.n_genes):
                self.assertTupleEqual(
                    diagnostics.eta_samples_for_gene(k).shape,
                    (diagnostics.num_chains, diagnostics.num_samples, int(diagnostics.R[k])),
                    msg=f'Draws of gene {k} of study {i} have the wrong dimensions'
                )

    def test_log_likelihood_eb_single_study_diagnostics(self):

        m = self.single.m

        # One study has no study axis, so the summary has one entry per gene and there is
        # one set of diagnostics, which covers every gene in the order of the rows of the curve
        for field in self.summary_single._fields:
            self.assertTupleEqual(np.asarray(getattr(self.summary_single, field)).shape, (m,), msg=f'summary.{field} of one study should have no study axis')
            self.assertTrue(np.all(np.isfinite(np.asarray(getattr(self.summary_single, field)))), msg=f'summary.{field} of one study should be finite, since it reports every gene')

        self.assertIsInstance(self.diagnostics_single, cov.EBDiagnostics, msg='One study should give one set of diagnostics rather than a tuple')
        diagnostics = self.diagnostics_single

        self.assertTrue(np.array_equal(np.asarray(diagnostics.gene_mask), np.arange(m)), msg='The diagnostics of one study should cover every gene in row order')
        self.assertTrue(np.array_equal(np.asarray(diagnostics.R), np.asarray(self.sum_stats[0].R)), msg='The diagnostics of one study report the wrong carrier counts')

        self.assertTrue(np.allclose(np.asarray(self.summary_single.accept_prob), np.asarray(diagnostics.mean_accept_prob().mean(axis=-1))), msg='The summary of one study disagrees with its diagnostics')
        self.assertTrue(np.array_equal(np.asarray(self.summary_single.step_size), np.asarray(diagnostics.step_size.min(axis=-1))), msg='The summary of one study disagrees with its diagnostics')
        self.assertTrue(np.array_equal(np.asarray(self.summary_single.start_error), np.asarray(diagnostics.start_error.max(axis=-1))), msg='The summary of one study disagrees with its diagnostics')

    def test_log_likelihood_eb_inference(self):

        lpv, lpv_mid, beta_lb, beta_ub = self.inference
        for name, value in zip(('lpv', 'lpv_mid', 'beta_lb', 'beta_ub'), self.inference):
            self.assertTupleEqual(value.shape, (self.meta.m,), msg=f'{name} should have one entry per gene')
        self.assertTrue(np.all(np.isfinite(lpv)) and np.all(lpv <= 1e-12), msg='The log p-values should be finite and at most zero')
        self.assertTrue(np.all(lpv_mid <= lpv + 1e-12), msg='The mid-p-value should not exceed the p-value')
        self.assertTrue(np.all(beta_lb < beta_ub), msg='The lower bound should be below the upper bound')

    def test_log_likelihood_eb_single_study_inference(self):

        # With one study there is nothing to pool, so this is the Poisson binomial test of
        # that study's own draws
        expected = self.rebuilt_inference(self.single, (self.diagnostics_single,))

        for name, value, reference, atol in zip(('lpv', 'lpv_mid', 'beta_lb', 'beta_ub'), self.inference_single, expected, (1e-8, 1e-8, 1e-3, 1e-3)):
            self.assertTrue(np.allclose(value, reference, atol=atol), msg=f'{name} of one study is not the test of its own draws')

    def test_log_likelihood_eb_inference_pools_the_studies(self):

        # The cases of every study together are Poisson binomial over the carriers of all
        # of them, with draw b of each study paired with draw b of the others. Rebuilt
        # here from the trimmed draws of each study, concatenated in study order.
        lpv, lpv_mid, beta_lb, beta_ub = self.inference
        expected = self.rebuilt_inference(self.meta, self.diagnostics)
        for gene in range(self.meta.m):
            expected_lpv, expected_lpv_mid, expected_lb, expected_ub = expected[:, gene]

            marker = self.meta.marker[gene]
            self.assertTrue(np.isclose(lpv[gene], expected_lpv), msg=f'The p-value of {marker} does not pool the studies')
            self.assertTrue(np.isclose(lpv_mid[gene], expected_lpv_mid), msg=f'The mid-p-value of {marker} does not pool the studies')
            self.assertTrue(np.isclose(beta_lb[gene], expected_lb, atol=1e-3), msg=f'The lower bound of {marker} does not pool the studies')
            self.assertTrue(np.isclose(beta_ub[gene], expected_ub, atol=1e-3), msg=f'The upper bound of {marker} does not pool the studies')

    def test_log_likelihood_eb_needs_a_chain(self):

        with self.assertRaises(ValueError, msg='No chains should raise'):
            self.meta.log_likelihood_eb(self.key, self.beta_grid, num_chains=0, verbose=False)


if __name__ == '__main__':

    unittest.main()
