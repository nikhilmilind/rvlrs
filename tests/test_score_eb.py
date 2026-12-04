import contextlib
import io
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np

from rvlrs import ScoreEB, ScoreGMM, ScoreRVLRS, ScoreSumStats

from .score_fixtures import (
    FAST_EB_OPTIONS,
    INF_MAC,
    MAX_MAC,
    PREVALENCE,
    TEST_DATA_DIR,
    ScoreTestCase,
    feasibility_eb,
    remove_simulation,
    simulate_sum_stats,
    x_chromosome_eb
)

OUTPUT_PREFIX = TEST_DATA_DIR / Path('score_eb/test_simulation')

# The simulation and the summary statistics derived from it are shared by every class in
# this module, since building them is the expensive part and none of the tests mutate them
SUM_STATS = None


def setUpModule():

    global SUM_STATS

    SUM_STATS = simulate_sum_stats(OUTPUT_PREFIX)


def tearDownModule():

    # Remove simulated genotypes and phenotypes from disk
    remove_simulation(OUTPUT_PREFIX)


class TestScoreEB(ScoreTestCase):

    @classmethod
    def setUpClass(cls):

        cls.eb, _ = cls.fitted_globals(SUM_STATS)
        cls.sum_stats = cls.eb.sum_stats
        cls.sum_stats.fit_contingency_counts(verbose=False)

    def test_init(self):

        # A copy with nothing fitted on it, since the fixture carries the whole fit
        sum_stats = self.unfitted_copy(self.sum_stats)
        eb = ScoreEB(sum_stats)

        self.assertIs(eb.sum_stats, sum_stats, msg='The summary statistics were not retained')
        self.assertEqual(eb.min_R, sum_stats.R.min(), msg='The minimum MAC is incorrect')
        self.assertEqual(eb.max_R, sum_stats.R.max(), msg='The maximum MAC is incorrect')

        # Nothing is estimated on construction, and the parameters that are fit live on
        # the summary statistics rather than here
        self.assertIsNone(sum_stats.omega_hat, msg='The prevalence should not be set on construction')
        self.assertIsNone(sum_stats.sigma2_eta_hat, msg='The covariate variance should not be set on construction')
        self.assertIsNone(sum_stats.eta_bar_hat, msg='The mean covariate values should not be set on construction')
        self.assertIsNone(eb.sigma_grid, msg='The prior grid should not be set on construction')
        self.assertIsNone(eb.eta_prior_hat, msg='The covariate prior should not be set on construction')
        self.assertIsNone(eb.eb_feasible, msg='The feasibility flags should not be set on construction')
        self.assertFalse(eb._eb_feasibility_checked, msg='Feasibility should not be checked on construction')

    def test_the_likelihoods_are_not_evaluated_here(self):

        # The curves are evaluated by ScoreRVLRS, from one or more fitted EB objects
        for name in ['log_likelihood_rss', 'log_likelihood_zero', 'log_likelihood_eb']:
            self.assertFalse(hasattr(self.eb, name), msg=f'{name} should live on ScoreRVLRS rather than here')

    def test_the_fixed_quantities_are_not_copied_onto_the_eb_object(self):

        # They are read from the summary statistics as they are needed, so overriding one
        # there has to reach an EB object that was built beforehand
        eb = ScoreEB(self.sum_stats)

        for name in ['omega_hat', 'sigma2_eta_hat', 'A_hat', 'eta_bar_hat']:
            self.assertFalse(hasattr(eb, name), msg=f'{name} should be read from the summary statistics rather than held here')

    def test_log_density(self):

        S_grid = np.linspace(-3, 3, 101)
        log_density = self.eb.log_density(S_grid, 0.1, 5)

        self.assertEqual(len(log_density), len(S_grid), msg='The output log density does not match the grid length')
        self.assertFalse(np.isinf(log_density).any(), msg='Infinite values in log density are not expected')
        self.assertFalse(np.isnan(log_density).any(), msg='NaN values in log density are unexpected')

    def test_log_density_is_normalized(self):

        # The density is over the observed score of one marker, so it has to integrate to
        # one over a grid wide enough to hold its whole support
        S_grid = np.linspace(-40, 40, 20_001)

        for beta, R in [(0.0, 5), (0.3, 10), (-0.5, 20)]:
            density = np.exp(self.eb.log_density(S_grid, beta, R))
            self.assertAlmostEqual(float(np.trapezoid(density, S_grid)), 1.0, places=4, msg='The log density does not integrate to one')


class TestFitContingencyCounts(ScoreTestCase):

    r'''The local parameters, which are recovered on the summary statistics.

    These live on `ScoreSumStats` rather than on the EB object because they are treated
    as fixed by everything downstream, but they are exercised here, against the simulated
    `regenie` output whose true contingency counts they have to recover.
    '''

    @classmethod
    def setUpClass(cls):

        cls.eb, _ = cls.fitted_globals(SUM_STATS)
        cls.sum_stats = cls.eb.sum_stats
        cls.sum_stats.fit_contingency_counts(verbose=False)

    def test_does_not_need_the_prevalence(self):

        sum_stats = self.unfitted_copy(self.sum_stats)
        sum_stats.fit_contingency_counts(verbose=False)

        self.assertIsNone(sum_stats.omega_hat, msg='The copy should carry no prevalence')
        self.assertTrue(np.allclose(np.asarray(sum_stats.eta_bar_hat), np.asarray(self.sum_stats.eta_bar_hat)), msg='The mean covariate values should not depend on the prevalence')

    def test_uses_the_known_contingency_counts(self):

        # The simulated output carries case allele counts, so there is nothing to estimate
        self.assertIsNotNone(SUM_STATS.A, msg='The fixture should carry the true contingency counts')
        self.assertTrue(np.array_equal(np.asarray(self.sum_stats.A), np.asarray(SUM_STATS.A)), msg='The known contingency counts should be used directly')

        self.assertEqual(self.sum_stats.eta_bar_hat.shape, (self.sum_stats.m,), msg='The mean covariate values have the wrong dimensions')
        self.assertTrue(np.all(np.isfinite(np.asarray(self.sum_stats.eta_bar_hat))), msg='The mean covariate values are not finite')

    def test_estimates_the_contingency_counts(self):

        eb, _ = self.fitted_globals(SUM_STATS)
        eb.sum_stats.fit_contingency_counts(force=True, verbose=False)

        # Forcing the estimate is how the estimator is checked against a simulation, and
        # at these allele counts it recovers the true table
        self.assertTrue(np.array_equal(np.asarray(eb.sum_stats.A), np.asarray(SUM_STATS.A)), msg='The estimated contingency counts do not recover the true ones')

    def test_the_eb_object_reads_them_back(self):

        # The EB object holds no copy, so recovering them after it was built, and after
        # its prior was fit, has to be enough to build a likelihood from it
        eb, _ = self.fitted_globals(SUM_STATS)
        eb.fit_simple_eb(verbose=False)

        with self.assertRaises(RuntimeError, msg='The likelihood should not be available before the counts are recovered'):
            ScoreRVLRS(eb, verbose=False)

        eb.sum_stats.fit_contingency_counts(verbose=False)

        self.assertIsNotNone(eb.sum_stats.eta_bar_hat, msg='The mean covariate values did not reach the EB object')
        rvlrs = ScoreRVLRS(eb, verbose=False)
        self.assertEqual(rvlrs.log_likelihood_zero(jnp.array([0.0])).shape, (eb.sum_stats.m, 1), msg='The likelihood is not available once the counts are recovered')


class TestScoreGMM(ScoreTestCase):

    @classmethod
    def setUpClass(cls):

        cls.sum_stats = SUM_STATS
        cls.gmm = ScoreGMM(cls.sum_stats, inf_R=INF_MAC, verbose=False)

    def test_init(self):

        self.assertIs(self.gmm.sum_stats, self.sum_stats, msg='The summary statistics were not retained')
        self.assertEqual(self.gmm.min_R, self.sum_stats.R.min(), msg='The minimum MAC is incorrect')
        self.assertEqual(self.gmm.inf_R, INF_MAC, msg='The inference MAC is incorrect')

    def test_init_drops_markers_above_the_inference_R(self):

        # The mixture has one component per possible contingency count, so markers above
        # the cutoff are dropped rather than fit
        self.assertEqual(self.gmm.S.shape, self.gmm.R.shape, msg='The retained statistics and allele counts disagree')
        self.assertTrue(np.all(np.asarray(self.gmm.R) <= INF_MAC), msg='Markers above the inference MAC were retained')
        self.assertEqual(len(self.gmm.R), int(np.sum(np.asarray(self.sum_stats.R) <= INF_MAC)), msg='The wrong number of markers was retained')

        # The fixture spans MAC values on both sides of the cutoff
        self.assertLess(len(self.gmm.R), self.sum_stats.m, msg='The fixture should contain markers above the inference MAC')

    def test_init_retains_the_contingency_counts(self):

        # The fixture is imported from `regenie` output, which carries the counts, and they
        # have to be masked alongside the statistics they belong to
        self.assertIsNotNone(self.gmm.A, msg='The contingency counts were not retained')
        self.assertEqual(self.gmm.A.shape, self.gmm.S.shape, msg='The retained counts and statistics disagree')

        inf_mask = np.asarray(self.sum_stats.R) <= INF_MAC
        np.testing.assert_array_equal(np.asarray(self.gmm.A), np.asarray(self.sum_stats.A)[inf_mask], err_msg='The wrong contingency counts were retained')

    def test_init_without_contingency_counts_leaves_them_unset(self):

        gmm = ScoreGMM(self.copy_without_contingency_counts(self.sum_stats), inf_R=INF_MAC, verbose=False)

        # This is what selects the mixture over the direct fit
        self.assertIsNone(gmm.A, msg='The contingency counts should be unset when the summary statistics carry none')

    def test_init_keeps_every_marker_when_the_cutoff_is_high(self):

        gmm = ScoreGMM(self.sum_stats, inf_R=MAX_MAC, verbose=False)

        self.assertEqual(len(gmm.R), self.sum_stats.m, msg='No markers should be dropped when the cutoff is above the largest MAC')

    def responsibilities(self, omega, sigma2_eta):

        # The responsibilities the expectation step would produce, written out here so
        # that the objective can be probed on its own
        R_vals = jnp.arange(self.gmm.min_R, self.gmm.inf_R + 1)

        log_Pi_hat = jnp.log(jnp.ones(self.gmm.inf_R + 1))[None, :] - jnp.log(R_vals + 1)[:, None]
        log_Pi_hat = jnp.where(jnp.arange(self.gmm.inf_R + 1)[None, :] < R_vals[:, None] + 1, log_Pi_hat, -jnp.inf)

        observable_acs = jnp.arange(0, self.gmm.inf_R + 1)
        S_k_l = observable_acs[None, :] - omega * self.gmm.R[:, None]
        S_k_l = jnp.where(observable_acs[None, :] > self.gmm.R[:, None], 0, S_k_l)

        P = self.gmm.R[:, None] * omega**2 * (1 - omega)**2

        weighted_pdf_evals = log_Pi_hat[self.gmm.R - self.gmm.min_R] + jsp.stats.norm.logpdf(
            self.gmm.S[:, None], loc=S_k_l, scale=jnp.sqrt(sigma2_eta * P)
        )

        return weighted_pdf_evals - jsp.special.logsumexp(weighted_pdf_evals, axis=1)[:, None]

    def theta(self, omega, sigma2_eta):

        # The objective is parameterized by the logit of the prevalence and the log of the
        # covariate value standard deviation, which is what the maximization step solves for
        return jnp.array([jsp.special.logit(omega), jnp.log(jnp.sqrt(sigma2_eta))])

    def test_nll_omega(self):

        log_post_probs = self.responsibilities(PREVALENCE, 0.2)

        for omega in np.linspace(0.05, 0.9, 8):
            nll = self.gmm.__nll_omega__(self.theta(omega, 0.2), log_post_probs)

            self.assertEqual(nll.shape, (), msg='The negative log-likelihood should be a scalar')
            self.assertFalse(jnp.isnan(nll), msg='The negative log-likelihood for omega evaluated to NaN')
            self.assertTrue(jnp.isfinite(nll), msg='The negative log-likelihood for omega is not finite')

    def test_nll_omega_is_minimized_near_the_true_prevalence(self):

        log_post_probs = self.responsibilities(PREVALENCE, 0.2)

        omega_grid = np.linspace(0.02, 0.6, 40)
        nll = np.array([
            float(self.gmm.__nll_omega__(self.theta(omega, 0.2), log_post_probs))
            for omega in omega_grid
        ])

        # This objective is what the maximization step minimizes, so its minimum has to
        # sit near the prevalence the data were simulated under
        self.assertAlmostEqual(float(omega_grid[nll.argmin()]), PREVALENCE, delta=0.03, msg='The objective is not minimized near the true prevalence')

    def test_nll_omega_is_minimized_near_the_true_variance(self):

        log_post_probs = self.responsibilities(PREVALENCE, 0.2)

        # The variance is solved for jointly with the prevalence, off the same objective
        sigma2_eta_grid = np.linspace(0.05, 1.0, 40)
        nll = np.array([
            float(self.gmm.__nll_omega__(self.theta(PREVALENCE, sigma2_eta), log_post_probs))
            for sigma2_eta in sigma2_eta_grid
        ])

        self.assertAlmostEqual(float(sigma2_eta_grid[nll.argmin()]), 0.2, delta=0.1, msg='The objective is not minimized near the variance the responsibilities were built at')

    def test_nll_omega_scores_every_observable_component(self):

        # The mixture runs over the components k = 0 to R inclusive, so the objective has
        # to score the k == R component rather than treat its residual as zero
        omega, sigma2_eta = 0.12, 0.2
        log_post_probs = self.responsibilities(PREVALENCE, sigma2_eta)

        S = np.asarray(self.gmm.S)
        R = np.asarray(self.gmm.R)
        post_probs = np.asarray(jnp.exp(log_post_probs))

        expected = 0.0
        for i in range(len(S)):
            P = R[i] * omega**2 * (1 - omega)**2
            for k in range(R[i] + 1):
                expected += post_probs[i, k] * float(jsp.stats.norm.logpdf(S[i], loc=k - omega * R[i], scale=np.sqrt(sigma2_eta * P)))
        expected = -expected / len(S)

        nll = float(self.gmm.__nll_omega__(self.theta(omega, sigma2_eta), log_post_probs))

        self.assertAlmostEqual(nll, expected, places=4, msg='The objective disagrees with a direct sum over the observable components')

    def test_nll_omega_is_differentiable(self):

        log_post_probs = self.responsibilities(PREVALENCE, 0.2)

        gradient = jax.grad(self.gmm.__nll_omega__)(self.theta(0.5, 0.2), log_post_probs)

        self.assertEqual(gradient.shape, (2,), msg='The objective should be differentiated with respect to both parameters')
        self.assertTrue(jnp.all(jnp.isfinite(gradient)), msg='The gradient of the negative log-likelihood is not finite')

        # The objective is minimized well below one half, so the gradient there has to
        # point back towards smaller values of the prevalence
        self.assertGreater(float(gradient[0]), 0.0, msg='Gradients should point towards low values of omega')

    def test_nll(self):

        for omega in np.linspace(0.05, 0.9, 8):
            nll = self.gmm.__nll__(self.theta(omega, 0.2))

            self.assertEqual(nll.shape, (), msg='The negative log-likelihood should be a scalar')
            self.assertFalse(jnp.isnan(nll), msg='The negative log-likelihood evaluated to NaN')
            self.assertTrue(jnp.isfinite(nll), msg='The negative log-likelihood is not finite')

    def test_nll_is_minimized_near_the_true_prevalence(self):

        # With the contingency counts known there is no mixture and no responsibilities, so
        # this objective is minimized directly at the prevalence the data were simulated under
        omega_grid = np.linspace(0.02, 0.6, 40)
        nll = np.array([
            float(self.gmm.__nll__(self.theta(omega, 0.2))) for omega in omega_grid
        ])

        self.assertAlmostEqual(float(omega_grid[nll.argmin()]), PREVALENCE, delta=0.03, msg='The objective is not minimized near the true prevalence')

    def test_nll_is_differentiable(self):

        gradient = jax.grad(self.gmm.__nll__)(self.theta(0.5, 0.2))

        self.assertEqual(gradient.shape, (2,), msg='The objective should be differentiated with respect to both parameters')
        self.assertTrue(jnp.all(jnp.isfinite(gradient)), msg='The gradient of the negative log-likelihood is not finite')

        # The objective is minimized well below one half, so the gradient there has to
        # point back towards smaller values of the prevalence
        self.assertGreater(float(gradient[0]), 0.0, msg='Gradients should point towards low values of omega')

    def test_fit_runs_the_mixture(self):

        sum_stats = self.copy_without_contingency_counts(self.sum_stats)
        gmm = ScoreGMM(sum_stats, inf_R=INF_MAC, verbose=False)

        converged = gmm.fit(PREVALENCE, 0.1, verbose=False)

        self.assertIsInstance(converged, bool, msg='The convergence flag should be a Python bool')
        self.assertTrue(converged, msg='EM did not converge in 100 iterations')

        # The mixture has to recover the same global parameters as the method of moments
        # does, since it differs only in treating the contingency count as latent
        self.assertLess(float(sum_stats.omega_hat), 0.15, msg='Estimated prevalence is too large')
        self.assertGreater(float(sum_stats.omega_hat), 0.05, msg='Estimated prevalence is too small')

        self.assertLess(float(sum_stats.sigma2_eta_hat), 0.25, msg='Estimated variance is too large')
        self.assertGreater(float(sum_stats.sigma2_eta_hat), 0.15, msg='Estimated variance is too small')

    def test_fit_ignores_the_contingency_counts(self):

        with_counts = self.unfitted_copy(self.sum_stats)
        ScoreGMM(with_counts, inf_R=INF_MAC, verbose=False).fit(PREVALENCE, 0.1, verbose=False)

        dropped = self.copy_without_contingency_counts(self.sum_stats)
        ScoreGMM(dropped, inf_R=INF_MAC, verbose=False).fit(PREVALENCE, 0.1, verbose=False)

        self.assertAlmostEqual(float(with_counts.omega_hat), float(dropped.omega_hat), places=5, msg='The mixture read the contingency counts for the prevalence')
        self.assertAlmostEqual(float(with_counts.sigma2_eta_hat), float(dropped.sigma2_eta_hat), places=5, msg='The mixture read the contingency counts for the variance')

    def test_fit_simple(self):

        sum_stats = self.unfitted_copy(self.sum_stats)
        gmm = ScoreGMM(sum_stats, inf_R=INF_MAC, verbose=False)

        converged = gmm.fit(PREVALENCE, 0.1, simple=True, verbose=False)

        self.assertIsInstance(converged, bool, msg='The convergence flag should be a Python bool')
        self.assertTrue(converged, msg='The simple normal fit did not converge')

        self.assertLess(float(sum_stats.omega_hat), 0.15, msg='Estimated prevalence is too large')
        self.assertGreater(float(sum_stats.omega_hat), 0.05, msg='Estimated prevalence is too small')

        self.assertLess(float(sum_stats.sigma2_eta_hat), 0.25, msg='Estimated variance is too large')
        self.assertGreater(float(sum_stats.sigma2_eta_hat), 0.15, msg='Estimated variance is too small')

    def test_fit_simple_minimizes_the_collapsed_likelihood(self):

        sum_stats = self.unfitted_copy(self.sum_stats)
        gmm = ScoreGMM(sum_stats, inf_R=INF_MAC, verbose=False)
        gmm.fit(PREVALENCE, 0.1, simple=True, verbose=False)
        at_fit = float(gmm.__nll__(self.theta(float(sum_stats.omega_hat), float(sum_stats.sigma2_eta_hat))))

        # The method of moments estimates the same model, but matches moments rather than
        # maximizing the likelihood, so it can only do as well or worse on this objective
        moments = self.unfitted_copy(self.sum_stats)
        moments.fit_global_params(inf_R=INF_MAC, verbose=False)
        at_moments = float(gmm.__nll__(self.theta(float(moments.omega_hat), float(moments.sigma2_eta_hat))))

        self.assertLessEqual(at_fit, at_moments + 1E-8, msg='The simple fit does not minimize the collapsed likelihood')

    def test_fit_simple_requires_contingency_counts(self):

        sum_stats = self.copy_without_contingency_counts(self.sum_stats)
        gmm = ScoreGMM(sum_stats, inf_R=INF_MAC, verbose=False)

        with self.assertRaises(RuntimeError, msg='The simple fit should not run without the contingency counts'):
            gmm.fit(PREVALENCE, 0.1, simple=True, verbose=False)

        self.assertIsNone(sum_stats.omega_hat, msg='The prevalence should not be written when the fit is refused')

    def test_fit_writes_to_the_summary_statistics(self):

        sum_stats = self.unfitted_copy(self.sum_stats)
        gmm = ScoreGMM(sum_stats, inf_R=INF_MAC, verbose=False)

        self.assertIsNone(sum_stats.omega_hat, msg='The prevalence should not be set before fitting')

        gmm.fit(PREVALENCE, 0.1, verbose=False)

        # The estimates live on the summary statistics, which is what the rest of the
        # pipeline reads them from
        self.assertIsNotNone(sum_stats.omega_hat, msg='The prevalence was not written to the summary statistics')
        self.assertIsNotNone(sum_stats.sigma2_eta_hat, msg='The covariate variance was not written to the summary statistics')


class TestFitGlobalParams(ScoreTestCase):

    r'''The method of moments estimates of the global parameters on `ScoreSumStats`.'''

    @classmethod
    def setUpClass(cls):

        cls.sum_stats = SUM_STATS

    def test_fit_global_params(self):

        eb, valid = self.fitted_globals(self.sum_stats)

        self.assertIsInstance(valid, jax.Array, msg='The validity flag should be a JAX array')
        self.assertEqual(valid.shape, (), msg='The validity flag should be a scalar')
        self.assertEqual(valid.dtype, jnp.bool_, msg='The validity flag should be a bool array')
        self.assertTrue(valid, msg='The estimates are invalid')

        sum_stats = eb.sum_stats

        self.assertLess(float(sum_stats.omega_hat), 0.15, msg='Estimated prevalence is too large')
        self.assertGreater(float(sum_stats.omega_hat), 0.05, msg='Estimated prevalence is too small')

        self.assertLess(float(sum_stats.sigma2_eta_hat), 0.25, msg='Estimated variance is too large')
        self.assertGreater(float(sum_stats.sigma2_eta_hat), 0.15, msg='Estimated variance is too small')

    def test_fit_global_params_matches_the_moments(self):

        sum_stats = self.unfitted_copy(self.sum_stats)
        sum_stats.fit_global_params(inf_R=INF_MAC, verbose=False)

        # The estimates are the first two moments of (A - S) / R over the selected markers
        mask = (np.asarray(sum_stats.R) <= INF_MAC) & (np.asarray(sum_stats.chrom) != 'X')
        S, A, R = (np.asarray(x, dtype=np.float64)[mask] for x in (sum_stats.S, sum_stats.A, sum_stats.R))
        x = (A - S) / R
        omega = x.mean()
        sigma2_eta = np.mean(R * (x - omega)**2) / (omega**2 * (1 - omega)**2)

        self.assertTrue(np.isclose(float(sum_stats.omega_hat), omega, rtol=1E-5, atol=0.0), msg='The prevalence is not the mean of (A - S) / R')
        self.assertTrue(np.isclose(float(sum_stats.sigma2_eta_hat), sigma2_eta, rtol=1E-5, atol=0.0), msg='The variance is not the scaled second moment of (A - S) / R')

    def test_fit_global_params_respects_the_inference_R(self):

        low = self.unfitted_copy(self.sum_stats)
        low.fit_global_params(inf_R=INF_MAC, verbose=False)

        high = self.unfitted_copy(self.sum_stats)
        high.fit_global_params(inf_R=MAX_MAC, verbose=False)

        # The fixture spans MAC values on both sides of the cutoff, so the two selections differ
        self.assertNotAlmostEqual(float(low.sigma2_eta_hat), float(high.sigma2_eta_hat), places=8, msg='The cutoff did not change which markers were used')

    def test_fit_global_params_requires_contingency_counts(self):

        sum_stats = self.copy_without_contingency_counts(self.sum_stats)

        with self.assertRaises(RuntimeError, msg='The method of moments should not run without the contingency counts'):
            sum_stats.fit_global_params(verbose=False)

    def test_fit_global_params_rejects_an_invalid_estimate(self):

        sum_stats = self.unfitted_copy(self.sum_stats)

        # With every marker at A = S, the prevalence estimate is zero and the variance is undefined
        sum_stats.A = sum_stats.S

        valid = sum_stats.fit_global_params(verbose=False)

        self.assertFalse(valid, msg='An estimate on the boundary should not be accepted')
        self.assertIsNone(sum_stats.omega_hat, msg='The prevalence should not be written when the estimate is invalid')
        self.assertIsNone(sum_stats.sigma2_eta_hat, msg='The variance should not be written when the estimate is invalid')

    def test_fit_global_params_writes_to_the_summary_statistics(self):

        sum_stats = self.unfitted_copy(self.sum_stats)

        self.assertIsNone(sum_stats.omega_hat, msg='The prevalence should not be set before fitting')

        sum_stats.fit_global_params(verbose=False)

        self.assertIsNotNone(sum_stats.omega_hat, msg='The prevalence was not written to the summary statistics')
        self.assertIsNotNone(sum_stats.sigma2_eta_hat, msg='The covariate variance was not written to the summary statistics')

        # An EB object built on them, before or after the fit, fits its prior at these
        # values, since it keeps no copy of its own
        self.assertIs(ScoreEB(sum_stats).sum_stats.omega_hat, sum_stats.omega_hat, msg='The prevalence did not reach an EB object built on the summary statistics')


class TestScoreEBFitEB(ScoreTestCase):

    r'''The full prior from `fit_eb`, fit on a subsample of the simulated genes.'''

    @classmethod
    def setUpClass(cls):

        cls.eb, (cls.converged, cls.mu_history, cls.upsilon_history) = cls.fitted_eb(SUM_STATS)
        cls.sum_stats = cls.eb.sum_stats
        cls.options = FAST_EB_OPTIONS

    def test_fit_eb_requires_the_global_parameters(self):

        with self.assertRaises(RuntimeError, msg='Fitting the covariate prior without the global parameters should raise'):
            ScoreEB(self.unfitted_copy(self.sum_stats)).fit_eb(jax.random.PRNGKey(0), verbose=False)

    def test_fit_eb_requires_the_covariate_variance(self):

        eb = ScoreEB(self.unfitted_copy(self.sum_stats))
        eb.sum_stats.omega_hat = jnp.asarray(PREVALENCE)

        with self.assertRaises(RuntimeError, msg='Fitting the covariate prior without the covariate variance should raise'):
            eb.fit_eb(jax.random.PRNGKey(0), verbose=False)

    def test_fit_eb_requires_the_contingency_counts(self):

        eb, _ = self.fitted_globals(self.sum_stats, inf_R=MAX_MAC)

        with self.assertRaises(RuntimeError, msg='Fitting the covariate prior before the local parameters should raise'):
            eb.fit_eb(jax.random.PRNGKey(0), verbose=False)

    def test_fit_eb(self):

        n_components = self.options.unimodal_upsilon_init_options.n_components

        self.assertTrue(self.converged, msg='The covariate prior did not converge under loose tolerances')

        self.assertIsNotNone(self.eb.sigma_grid, msg='The prior grid was not set')
        self.assertEqual(self.eb.sigma_grid.shape, (n_components,), msg='The prior grid has the wrong dimensions')
        self.assertTrue(np.all(np.asarray(self.eb.sigma_grid) > 0), msg='The prior scales should be positive')

        # The prior is only saved on convergence
        self.assertIsNotNone(self.eb.eta_prior_hat, msg='The covariate prior was not saved after converging')
        self.assertTrue(np.isfinite(float(self.eb.eta_prior_hat.mu)), msg='The prior location is not finite')
        self.assertAlmostEqual(float(self.eb.eta_prior_hat.upsilon.sum()), 1.0, places=6, msg='The prior weights do not sum to one')

    def test_fit_eb_feasibility(self):

        # Simulated genotypes are unit dosage, so every gene of the fixture is one the
        # EB likelihood can represent
        self.assertIsNotNone(self.eb.eb_feasible, msg='The feasibility of each gene was not recorded')
        self.assertEqual(self.eb.eb_feasible.shape, (self.sum_stats.m,), msg='The feasibility flags have the wrong dimensions')
        self.assertTrue(bool(jnp.all(self.eb.eb_feasible)), msg='A simulated gene was reported as impossible to represent')
        self.assertTrue(self.eb._eb_feasibility_checked, msg='The fit did not record that feasibility was checked')

    def test_fit_eb_histories(self):

        n_components = self.options.unimodal_upsilon_init_options.n_components

        self.assertEqual(self.mu_history.ndim, 1, msg='The location history should be one dimensional')
        self.assertEqual(self.upsilon_history.shape, (len(self.mu_history), n_components), msg='The weight history has the wrong dimensions')

        self.assertTrue(np.all(np.isfinite(np.asarray(self.mu_history))), msg='The location history is not finite')
        self.assertTrue(np.allclose(np.asarray(self.upsilon_history).sum(axis=1), 1.0, atol=1E-6), msg='The weight history does not stay on the simplex')


class TestScoreEBFeasibility(unittest.TestCase):

    r'''Genes whose summary statistics the EB likelihood cannot represent.

    The covariate values have to reproduce a Bernoulli mean and a Bernoulli variance over
    the same carriers, so the reported Fisher information cannot exceed the reported
    excess of cases. A burden score whose carriers hold more than one qualifying allele
    breaks that, since the information then grows with the sum of squared dosages while
    the minor allele count only grows with the dosages themselves.

    The fixture is `score_fixtures.feasibility_eb`, whose `INFEASIBLE` gene is a real one.
    '''

    OPTIONS = FAST_EB_OPTIONS

    def test_the_bound_is_violated(self):

        _, sum_stats = feasibility_eb()

        gene = int(np.nonzero(sum_stats.marker == 'INFEASIBLE')[0][0])

        # The variance of a sum of Bernoulli draws cannot exceed its mean, and this gene
        # asks for an information well above both that and the equal-values bound
        sum_sigma = float(sum_stats.A[gene] - sum_stats.S[gene])
        information = float(sum_stats.V[gene])
        bound = sum_sigma * (1 - sum_sigma / float(sum_stats.R[gene]))

        self.assertGreater(information, sum_sigma, msg='The test gene is not the pathological one it is meant to be')
        self.assertGreater(information, bound, msg='The test gene does not violate the equal-values bound')

    def test_fit_eb_records_the_infeasible_gene(self):

        eb, sum_stats = feasibility_eb()
        eb.fit_eb(jax.random.PRNGKey(1), batch_size=4, max_epochs=2, options=self.OPTIONS, verbose=False)

        gene = int(np.nonzero(sum_stats.marker == 'INFEASIBLE')[0][0])
        feasible = np.asarray(eb.eb_feasible)

        self.assertFalse(bool(feasible[gene]), msg='The impossible gene was reported as representable')
        self.assertEqual(int((~feasible).sum()), 1, msg='A gene the model can represent was flagged as well')

    def test_fit_eb_reports_the_infeasible_gene(self):

        eb, _ = feasibility_eb()

        # The count has to reach the user, since nothing downstream fails: the curve for
        # such a gene comes back finite and smooth
        # `tqdm` writes its bars to stderr, so that has to be swallowed as well
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            eb.fit_eb(jax.random.PRNGKey(1), batch_size=4, max_epochs=2, options=self.OPTIONS, verbose=True)

        message = out.getvalue()

        self.assertIn('1 of 4 genes', message, msg='The number of impossible genes was not reported')
        self.assertIn('eb_feasible', message, msg='The message does not say where to find them')

    def test_fit_eb_is_silent_when_every_gene_is_representable(self):

        eb, sum_stats = feasibility_eb()

        # Overwrite the pathological gene with a representable one, so that nothing is
        # reported
        sum_stats.V = sum_stats.V.at[np.nonzero(sum_stats.marker == 'INFEASIBLE')[0][0]].set(1 / 2.5**2)

        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            eb.fit_eb(jax.random.PRNGKey(1), batch_size=4, max_epochs=2, options=self.OPTIONS, verbose=True)

        self.assertTrue(bool(jnp.all(eb.eb_feasible)), msg='A representable gene was flagged')
        self.assertNotIn('genes have summary statistics', out.getvalue(), msg='Nothing should be reported when every gene is representable')

    def test_fit_simple_eb_records_the_infeasible_gene(self):

        eb, sum_stats = feasibility_eb()

        # The closed-form prior makes the EB likelihood available too, so it has
        # to report the same genes as fit_eb
        eb.fit_simple_eb(verbose=False)

        gene = int(np.nonzero(sum_stats.marker == 'INFEASIBLE')[0][0])

        self.assertFalse(bool(eb.eb_feasible[gene]), msg='The impossible gene was reported as representable')
        self.assertEqual(int((~np.asarray(eb.eb_feasible)).sum()), 1, msg='A gene the model can represent was flagged as well')
        self.assertTrue(eb._eb_feasibility_checked, msg='The check against the contingency counts was not recorded')

    def test_fit_simple_eb_without_the_local_parameters(self):

        # fit_simple_eb needs no local parameters, but the check does, since it compares
        # the information against the excess of cases. The prior is still fit, and the
        # check is left for the ScoreRVLRS constructor to run. These statistics report no
        # case allele counts, so nothing is available until they are recovered
        eb, _ = feasibility_eb(run_fit_contingency_counts=False, report_A=False)
        eb.fit_simple_eb(verbose=False)

        self.assertIsNone(eb.eb_feasible, msg='Feasibility was reported without the contingency counts')
        self.assertFalse(eb._eb_feasibility_checked, msg='The check was recorded as run without the contingency counts')
        self.assertIsNotNone(eb.eta_prior_hat, msg='The prior was not fit')

    def test_the_check_requires_the_local_parameters(self):

        eb, _ = feasibility_eb(run_fit_contingency_counts=False, report_A=False)

        with self.assertRaises(RuntimeError, msg='Checking feasibility without the contingency counts should raise'):
            eb._check_eb_feasibility(verbose=False)

    @staticmethod
    def on_bound_eb(scale=1.0):

        r'''The representable genes of `feasibility_eb`, with `GENE1` moved onto the bound.

        `scale` multiplies its information, so values within rounding error of one land on
        either side of the bound.
        '''

        eb, sum_stats = feasibility_eb(drop_infeasible=True)

        gene = int(np.nonzero(sum_stats.marker == 'GENE1')[0][0])
        sum_sigma = sum_stats.A[gene] - sum_stats.S[gene]
        bound = sum_sigma * (1 - sum_sigma / sum_stats.R[gene])
        sum_stats.V = sum_stats.V.at[gene].set(scale * bound)

        return eb, sum_stats, gene

    def test_genes_on_the_bound_are_excluded(self):

        # Only equal covariate values reproduce such a gene, and the sampler cannot move
        # from its starting point there. Rounding puts it on either side of the bound
        for scale in [1 - 1E-15, 1.0, 1 + 1E-15]:

            eb, _, gene = self.on_bound_eb(scale)
            eb._check_eb_feasibility(verbose=False)

            feasible = np.asarray(eb.eb_feasible)

            self.assertFalse(bool(feasible[gene]), msg=f'A gene on the bound, scaled by {scale}, was reported as representable')
            self.assertEqual(int((~feasible).sum()), 1, msg='A gene off the bound was flagged as well')

    def test_genes_near_the_bound_are_kept(self):

        eb, _, _ = self.on_bound_eb(1 - 1E-4)
        eb._check_eb_feasibility(verbose=False)

        self.assertTrue(bool(jnp.all(eb.eb_feasible)), msg='A gene inside the bound was flagged')

    def test_genes_on_the_bound_are_reported_separately(self):

        # A gene that rounds above the bound is still on it, not impossible to represent
        eb, _, _ = self.on_bound_eb(1 + 1E-15)

        with contextlib.redirect_stdout(io.StringIO()) as out:
            eb._check_eb_feasibility(verbose=True)

        message = out.getvalue()

        self.assertIn('1 of 3 genes have a Fisher information on the bound', message, msg='The number of genes on the bound was not reported')
        self.assertIn('log_likelihood_zero', message, msg='The message does not say what to use instead')
        self.assertNotIn('no assignment of covariate values', message, msg='A gene on the bound was reported as impossible to represent')

    def test_reverting_the_firth_correction_lands_on_the_bound(self):

        # The reversion assumes every carrier shares one covariate value, which is the
        # configuration the bound describes
        marker = np.array(['FIRTH', 'GENE1'])
        chrom = np.array(['1', '2'])
        beta_hat = np.array([0.8, 0.1])
        se_hat = np.array([0.4, 0.9])
        R = np.array([60, 20])
        A = np.array([9, 2])

        _, sum_stats = ScoreSumStats.revert_firth(
            marker, chrom, beta_hat, se_hat, R, n=10_000, A=A,
            possibly_firth=np.array([True, False]), verbose=False
        )
        sum_stats.fit_contingency_counts(verbose=False)

        eb = ScoreEB(sum_stats)
        eb._check_eb_feasibility(verbose=False)

        gene = int(np.nonzero(sum_stats.marker == 'FIRTH')[0][0])

        self.assertFalse(bool(eb.eb_feasible[gene]), msg='The Firth-reverted gene was reported as representable')

    def test_fit_eb_batches_that_do_not_divide_the_genes(self):

        eb, _ = feasibility_eb()

        # Three of the four genes are fit, so a batch size of two leaves a short final
        # batch. The permutation is padded up to a whole number of batches and the padding
        # dropped, so the gene count need not divide the batch size
        _, mu_history, _ = eb.fit_eb(
            jax.random.PRNGKey(1), batch_size=2, max_epochs=1, options=self.OPTIONS, verbose=False
        )

        self.assertEqual(len(mu_history), 2, msg='The short final batch was not run')

    def test_fit_eb_excludes_the_infeasible_gene(self):

        # Fitting with the gene present, and fitting a dataset it was never in, have to
        # agree exactly. Anything else means it still reached the shared prior
        with_gene, _ = feasibility_eb()
        without_gene, _ = feasibility_eb(n_genes=4, drop_infeasible=True)

        _, mu_with, upsilon_with = with_gene.fit_eb(
            jax.random.PRNGKey(1), batch_size=3, max_epochs=2, options=self.OPTIONS, verbose=False
        )
        _, mu_without, upsilon_without = without_gene.fit_eb(
            jax.random.PRNGKey(1), batch_size=3, max_epochs=2, options=self.OPTIONS, verbose=False
        )

        self.assertTrue(np.array_equal(np.asarray(mu_with), np.asarray(mu_without)), msg='The impossible gene still moved the prior location')
        self.assertTrue(np.array_equal(np.asarray(upsilon_with), np.asarray(upsilon_without)), msg='The impossible gene still moved the mixture weights')

    def test_fit_eb_reports_the_genes_it_fits(self):

        eb, _ = feasibility_eb()

        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            eb.fit_eb(jax.random.PRNGKey(1), batch_size=4, max_epochs=2, options=self.OPTIONS, verbose=True)

        self.assertIn('remaining 3 genes', out.getvalue(), msg='The user was not told how many genes the prior was fit on')

    def test_fit_eb_requires_one_representable_gene(self):

        eb, sum_stats = feasibility_eb()

        # Every gene asks for an information above its own excess of cases, so there is
        # nothing left to fit and saying so beats fitting nothing
        sum_stats.V = jnp.full(sum_stats.m, 1 / 0.01**2)

        with self.assertRaises(RuntimeError, msg='Fitting with no representable gene should raise'):
            eb.fit_eb(jax.random.PRNGKey(1), batch_size=4, max_epochs=2, options=self.OPTIONS, verbose=False)


class TestScoreEBSimpleEB(ScoreTestCase):

    r'''The closed-form prior from `fit_simple_eb`, which needs no sampling.'''

    @classmethod
    def setUpClass(cls):

        cls.sum_stats = SUM_STATS.sample(jax.random.PRNGKey(0), 40)
        cls.eb, _ = cls.fitted_globals(cls.sum_stats, inf_R=MAX_MAC)

    def test_fit_simple_eb_requires_the_prevalence(self):

        with self.assertRaises(RuntimeError, msg='Fitting the simple prior without the prevalence should raise'):
            ScoreEB(self.unfitted_copy(self.sum_stats)).fit_simple_eb(verbose=False)

    def test_fit_simple_eb_requires_the_covariate_variance(self):

        eb = ScoreEB(self.unfitted_copy(self.sum_stats))
        eb.sum_stats.omega_hat = jnp.asarray(PREVALENCE)

        with self.assertRaises(RuntimeError, msg='Fitting the simple prior without the covariate variance should raise'):
            eb.fit_simple_eb(verbose=False)

    def test_fit_simple_eb_does_not_require_the_contingency_counts(self):

        eb, _ = self.fitted_globals(self.sum_stats, inf_R=MAX_MAC)

        # Unlike fit_eb, the simple prior is closed form and never touches the local
        # parameters, so it must be callable straight after the global fit
        eb.fit_simple_eb(verbose=False)

        self.assertIsNotNone(eb.eta_prior_hat, msg='The simple prior was not set without the contingency counts')

    def test_fit_simple_eb_grid(self):

        eb, _ = self.fitted_globals(self.sum_stats, inf_R=MAX_MAC)
        eb.fit_simple_eb(verbose=False)

        # A single mixture component, so the grid holds one scale, laid out the same way
        # as the grid that fit_eb produces
        self.assertEqual(eb.sigma_grid.shape, (1,), msg='The prior grid has the wrong dimensions')
        self.assertAlmostEqual(
            float(eb.sigma_grid[0]), float(jnp.sqrt(eb.sum_stats.sigma2_eta_hat)), places=6,
            msg='The prior scale should be the standard deviation implied by the covariate variance'
        )

    def test_fit_simple_eb_parameters(self):

        eb, _ = self.fitted_globals(self.sum_stats, inf_R=MAX_MAC)
        eb.fit_simple_eb(verbose=False)

        # The prior is centred on the log odds of the prevalence, which is where the
        # covariate values of a null gene's carriers sit
        self.assertAlmostEqual(
            float(eb.eta_prior_hat.mu), float(jsp.special.logit(eb.sum_stats.omega_hat)), places=6,
            msg='The prior location is not the logit of the prevalence'
        )

        self.assertEqual(eb.eta_prior_hat.upsilon.shape, (1,), msg='The prior weights have the wrong dimensions')
        self.assertAlmostEqual(float(eb.eta_prior_hat.upsilon.sum()), 1.0, places=6, msg='The prior weights do not sum to one')

    def test_fit_simple_eb_tracks_the_global_parameters(self):

        eb, _ = self.fitted_globals(self.sum_stats, inf_R=MAX_MAC)

        # The prior is a pure function of the global parameters, so overriding them by
        # hand has to move it
        eb.sum_stats.omega_hat = jnp.asarray(0.25)
        eb.sum_stats.sigma2_eta_hat = jnp.asarray(4.0)
        eb.fit_simple_eb(verbose=False)

        self.assertAlmostEqual(float(eb.eta_prior_hat.mu), float(jsp.special.logit(0.25)), places=6, msg='The prior location did not follow the prevalence')
        self.assertAlmostEqual(float(eb.sigma_grid[0]), 2.0, places=6, msg='The prior scale did not follow the covariate variance')


class TestScoreEBOnTheXChromosome(unittest.TestCase):

    r'''The EB fits applied to genes on the sex chromosome.

    The EB likelihood constrains the covariate values of a gene's carriers to reproduce a
    score and an information computed from an allele count of exchangeable Bernoulli
    contributions. Hemizygous males break that on the X chromosome, so those genes are left
    out of the fits rather than fit badly. Everything here checks that they are, and that
    the user is told.
    '''

    OPTIONS = FAST_EB_OPTIONS

    def x_gene(self, sum_stats):

        return int(np.nonzero(sum_stats.marker == 'XGENE')[0][0])

    def test_the_fixture_is_otherwise_representable(self):

        # Every gene here is one the EB likelihood could represent, so the only exclusion
        # any of these tests sees is the chromosome
        eb, _ = x_chromosome_eb(chrom=('4', '1', '2', '3'))
        eb._check_eb_feasibility(verbose=False)

        self.assertTrue(bool(jnp.all(eb.eb_feasible)), msg='The fixture genes are not all representable')

    def test_fit_eb_excludes_the_x_gene(self):

        eb, sum_stats = x_chromosome_eb()
        eb.fit_eb(jax.random.PRNGKey(1), batch_size=4, max_epochs=2, options=self.OPTIONS, verbose=False)

        feasible = np.asarray(eb.eb_feasible)

        self.assertFalse(bool(feasible[self.x_gene(sum_stats)]), msg='The X chromosome gene was kept in the fit')
        self.assertEqual(int((~feasible).sum()), 1, msg='An autosomal gene was excluded as well')

    def test_fit_eb_reports_the_x_gene(self):

        eb, _ = x_chromosome_eb()

        # `tqdm` writes its bars to stderr, so that has to be swallowed as well
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            eb.fit_eb(jax.random.PRNGKey(1), batch_size=4, max_epochs=2, options=self.OPTIONS, verbose=True)

        message = out.getvalue()

        self.assertIn('1 of 4 genes are on the X chromosome', message, msg='The X chromosome genes were not reported')
        self.assertIn('eb_feasible', message, msg='The message does not say where to find them')
        self.assertIn('log_likelihood_zero', message, msg='The message does not say what to do instead')

    def test_fit_simple_eb_excludes_the_x_gene(self):

        eb, sum_stats = x_chromosome_eb()
        eb.fit_simple_eb(verbose=False)

        self.assertFalse(bool(eb.eb_feasible[self.x_gene(sum_stats)]), msg='The X chromosome gene was kept in the fit')
        self.assertEqual(int((~np.asarray(eb.eb_feasible)).sum()), 1, msg='An autosomal gene was excluded as well')

    def test_fit_simple_eb_excludes_the_x_gene_without_the_local_parameters(self):

        # The closed-form prior needs no local parameters, and the chromosome of a gene is
        # known whether or not they have been fit
        eb, sum_stats = x_chromosome_eb(run_fit_contingency_counts=False)

        with contextlib.redirect_stdout(io.StringIO()) as out:
            eb.fit_simple_eb(verbose=True)

        self.assertIsNotNone(eb.eb_feasible, msg='The X chromosome gene was not recorded')
        self.assertFalse(bool(eb.eb_feasible[self.x_gene(sum_stats)]), msg='The X chromosome gene was kept in the fit')
        self.assertIn('X chromosome', out.getvalue(), msg='The X chromosome gene was not reported')

    def test_the_x_exclusion_is_not_mistaken_for_the_check(self):

        # The chromosome exclusion writes to the same flag, so it must not be recorded as
        # the check against the contingency counts, which ScoreRVLRS still has to run
        eb, _ = x_chromosome_eb(run_fit_contingency_counts=False, report_A=False)
        eb.fit_simple_eb(verbose=False)

        self.assertIsNotNone(eb.eb_feasible, msg='The X chromosome gene was not recorded')
        self.assertFalse(eb._eb_feasibility_checked, msg='The chromosome exclusion was recorded as the full check')

    def test_nothing_is_reported_without_an_x_gene(self):

        eb, _ = x_chromosome_eb(chrom=('4', '1', '2', '3'))

        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            eb.fit_eb(jax.random.PRNGKey(1), batch_size=4, max_epochs=2, options=self.OPTIONS, verbose=True)

        self.assertTrue(bool(jnp.all(eb.eb_feasible)), msg='An autosomal gene was excluded')
        self.assertNotIn('X chromosome', out.getvalue(), msg='The X chromosome was mentioned with no gene on it')

    def test_every_gene_on_the_x_chromosome(self):

        eb, _ = x_chromosome_eb(chrom=('X', 'X', 'X', 'X'))

        with self.assertRaises(RuntimeError, msg='Fitting the prior on no gene at all should raise'):
            eb.fit_eb(jax.random.PRNGKey(1), batch_size=4, max_epochs=2, options=self.OPTIONS, verbose=False)


class TestScoreGMMOnTheXChromosome(unittest.TestCase):

    r'''The global parameter estimates applied to markers on the sex chromosome.

    Both the method of moments and the mixture leave out the same markers. The model reads the MAC of a marker as a count of alleles each carried by an
    individual with the same prevalence, which is what hemizygous males break. Those
    markers are left out of the fit rather than fit badly, in the same way and for the same
    reason as in the EB likelihood.
    '''

    @staticmethod
    def sum_stats_with(chrom=('X', '1', '2', '3'), A=None):

        marker = np.array(['XGENE', 'GENE1', 'GENE2', 'GENE3'])

        return ScoreSumStats(
            marker, np.array(chrom), np.array([0.15, 0.1, -0.2, 0.3]),
            np.array([0.9, 0.9, 1.1, 0.8]), np.array([20, 20, 24, 18]), n=532_708,
            A=A, verbose=False
        )

    @classmethod
    def gmm_with(cls, chrom=('X', '1', '2', '3'), inf_R=200, verbose=False):

        sum_stats = cls.sum_stats_with(chrom)

        return ScoreGMM(sum_stats, inf_R=inf_R, verbose=verbose), sum_stats

    def test_the_x_marker_is_dropped(self):

        gmm, sum_stats = self.gmm_with()

        self.assertEqual(len(gmm.R), 3, msg='The X chromosome marker was kept')
        self.assertEqual(gmm.S.shape, gmm.R.shape, msg='The retained statistics and allele counts disagree')

        # The dropped marker is the one on the X chromosome, not merely one of them
        x_gene = int(np.nonzero(sum_stats.marker == 'XGENE')[0][0])
        self.assertNotIn(float(sum_stats.S[x_gene]), [float(x) for x in gmm.S], msg='The wrong marker was dropped')

    def test_the_x_marker_is_reported(self):

        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.gmm_with(verbose=True)

        self.assertIn('1 markers are on the X chromosome', out.getvalue(), msg='The X chromosome marker was not reported')

    def test_nothing_is_reported_without_an_x_marker(self):

        with contextlib.redirect_stdout(io.StringIO()) as out:
            gmm, sum_stats = self.gmm_with(chrom=('4', '1', '2', '3'), verbose=True)

        self.assertEqual(len(gmm.R), sum_stats.m, msg='An autosomal marker was dropped')
        self.assertEqual(out.getvalue(), '', msg='The X chromosome was mentioned with no marker on it')

    def test_every_marker_on_the_x_chromosome(self):

        with self.assertRaises(ValueError, msg='Fitting the global parameters on no marker at all should raise'):
            self.gmm_with(chrom=('X', 'X', 'X', 'X'))

    def test_the_inference_R_still_applies(self):

        # Both exclusions are applied, not one or the other
        with self.assertRaises(ValueError, msg='An empty selection should raise whichever exclusion emptied it'):
            self.gmm_with(inf_R=1)

    def test_the_method_of_moments_drops_the_x_marker(self):

        sum_stats = self.sum_stats_with(A=np.array([4, 3, 2, 5]))

        with contextlib.redirect_stdout(io.StringIO()) as out:
            sum_stats.fit_global_params(verbose=True)

        self.assertIn('1 markers are on the X chromosome', out.getvalue(), msg='The X chromosome marker was not reported')

        # The estimate has to be the one over the autosomal markers only
        autosomal = np.asarray(sum_stats.chrom) != 'X'
        S, A, R = (np.asarray(x, dtype=np.float64)[autosomal] for x in (sum_stats.S, sum_stats.A, sum_stats.R))
        self.assertTrue(np.isclose(float(sum_stats.omega_hat), ((A - S) / R).mean(), rtol=1E-6), msg='The X chromosome marker entered the estimate')

    def test_the_method_of_moments_on_every_marker_on_the_x_chromosome(self):

        sum_stats = self.sum_stats_with(chrom=('X', 'X', 'X', 'X'), A=np.array([4, 3, 2, 5]))

        with self.assertRaises(ValueError, msg='Estimating the global parameters on no marker at all should raise'):
            sum_stats.fit_global_params(verbose=False)


if __name__ == '__main__':

    unittest.main()
