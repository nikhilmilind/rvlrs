import unittest

import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import scipy as sp

from rvlrs import SinhTrapezoidInfIntegrator
from rvlrs.inference import SpikeAndSlabNormalPrior


class SpikeAndSlabNormalPriorTestCase(unittest.TestCase):

    r'''A spike-and-slab fixture, whose posterior is available in closed form.

    A fraction $\pi_0$ of the effects are exactly zero and the rest are drawn from a
    normal slab, with normal observations around them. The slab is conjugate to the
    likelihood, so the spike responsibility and the slab posterior are both exact, and so
    is every posterior summary.

    The slab is given a standard deviation comparable to the observation noise. A much
    narrower slab would be nearly indistinguishable from the spike, which leaves the split
    between the two only weakly identified.
    '''

    @classmethod
    def setUpClass(cls):

        cls.generator = np.random.default_rng(42)

        cls.int_points = 400
        cls.T = 3

        cls.m = 2000
        cls.mu = -0.5
        cls.sigma = 0.8
        cls.pi_0 = 0.6
        cls.se = 1.0

        spike = cls.generator.binomial(1, cls.pi_0, cls.m)
        cls.beta = np.where(spike == 1, 0.0, cls.generator.normal(cls.mu, cls.sigma, cls.m))
        cls.beta_hat = cls.generator.normal(cls.beta, cls.se)

        # The likelihood is indexed by a traced gene mask during fitting, so the
        # observations have to be a `jax` array rather than a `numpy` one
        cls.beta_hat_jnp = jnp.asarray(cls.beta_hat)

        # A per-gene offset, which the log evidence should be invariant to
        cls.offset = jnp.asarray(cls.generator.normal(0.0, 500.0, cls.m))

        cls.mle = cls.marginal_maximum_likelihood()

    @classmethod
    def log_likelihood(cls, beta_grid, gene_mask=None):

        if gene_mask is None:
            gene_mask = jnp.arange(cls.m)

        return jsp.stats.norm.logpdf(
            cls.beta_hat_jnp[gene_mask].reshape(-1, 1),
            loc=beta_grid.reshape(1, -1), scale=cls.se
        )

    @classmethod
    def log_likelihood_offset(cls, beta_grid, gene_mask=None):

        if gene_mask is None:
            gene_mask = jnp.arange(cls.m)

        return cls.log_likelihood(beta_grid, gene_mask) + cls.offset[gene_mask].reshape(-1, 1)

    @classmethod
    def marginal_maximum_likelihood(cls, max_iter=200_000, tol=1E-13):

        # Marginally the observations are a two-component mixture, a spike convolved with
        # the noise and the slab convolved with the noise. The maximum likelihood estimate
        # is found here by expectation maximization, independently of the fit under test
        mu, variance, pi_0 = 0.0, 1.0, 0.5

        for _ in range(max_iter):
            spike_density = pi_0 * sp.stats.norm.pdf(cls.beta_hat, 0.0, cls.se)
            slab_density = (1 - pi_0) * sp.stats.norm.pdf(cls.beta_hat, mu, np.sqrt(variance + cls.se**2))

            slab = slab_density / (spike_density + slab_density)

            pi_0_new = 1 - slab.mean()
            mu_new = (slab * cls.beta_hat).sum() / slab.sum()
            variance_new = max((slab * ((cls.beta_hat - mu_new)**2 - cls.se**2)).sum() / slab.sum(), 1E-12)

            if max(abs(pi_0_new - pi_0), abs(mu_new - mu), abs(variance_new - variance)) < tol:
                return mu_new, np.sqrt(variance_new), pi_0_new

            mu, variance, pi_0 = mu_new, variance_new, pi_0_new

        return mu, np.sqrt(variance), pi_0

    @classmethod
    def fitted_prior(cls, log_f=None, latent_omega=None, max_epochs=500):

        prior = SpikeAndSlabNormalPrior(
            cls.m, latent_omega=latent_omega, int_points=cls.int_points, T=cls.T
        )
        converged = prior.fit(
            log_f if log_f is not None else cls.log_likelihood,
            max_epochs=max_epochs, verbose=False
        )

        return prior, converged

    def summaries(self, prior, log_f=None, ci_coverage=0.95, use_pi_0_hat=True):

        prior.posterior_inference(
            log_f if log_f is not None else self.log_likelihood, use_pi_0_hat=use_pi_0_hat,
            ci_coverage=ci_coverage, ci_low=-12, ci_high=12, ci_points=3001
        )

        return prior.post_means, prior.ci_lb, prior.ci_ub, prior.lfdr, prior.lfsr

    def conjugate_posterior(self, prior):

        # The spike and the slab compete for each observation, and the slab is conjugate,
        # so the posterior is a point mass at zero mixed with a normal density
        mu_hat = float(prior.mu_hat)
        sigma_hat = float(prior.sigma_hat)
        pi_0_hat = float(prior.pi_0_hat)

        spike_density = pi_0_hat * sp.stats.norm.pdf(self.beta_hat, 0.0, self.se)
        slab_density = (1 - pi_0_hat) * sp.stats.norm.pdf(self.beta_hat, mu_hat, np.sqrt(sigma_hat**2 + self.se**2))

        spike = spike_density / (spike_density + slab_density)

        variance = 1 / (1 / self.se**2 + 1 / sigma_hat**2)
        mean = variance * (self.beta_hat / self.se**2 + mu_hat / sigma_hat**2)

        return spike, mean, np.sqrt(variance)


class TestSpikeAndSlabNormalPriorInit(SpikeAndSlabNormalPriorTestCase):

    def test_init(self):

        prior = SpikeAndSlabNormalPrior(self.m, int_points=self.int_points, T=self.T)

        self.assertEqual(prior.m, self.m, msg='The number of markers was not retained')
        self.assertIsNone(prior.omega, msg='The prior should default to the log-odds scale')

        self.assertIsInstance(prior.integrator, SinhTrapezoidInfIntegrator)
        self.assertEqual(prior.integrator.N, self.int_points, msg='The integration points were not passed to the integrator')

        # Nothing is estimated on construction
        self.assertIsNone(prior.theta_hat, msg='The parameters should not be set on construction')

    def test_init_passes_keywords_to_the_integrator(self):

        prior = SpikeAndSlabNormalPrior(self.m, int_points=self.int_points, T=5)

        self.assertAlmostEqual(prior.integrator.T, 5, places=10, msg='The half-width was not passed to the integrator')

    def test_init_on_the_latent_scale(self):

        prior = SpikeAndSlabNormalPrior(self.m, latent_omega=0.1, int_points=self.int_points, T=self.T)

        self.assertAlmostEqual(prior.omega, 0.1, places=10, msg='The prevalence was not retained')


class TestSpikeAndSlabNormalPriorFit(SpikeAndSlabNormalPriorTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior, cls.converged = cls.fitted_prior()

    def test_fit(self):

        self.assertTrue(self.converged, msg='The fitting procedure did not converge')

        self.assertTrue(np.isfinite(float(self.prior.mu_hat)), msg='The estimated slab mean is not finite')
        self.assertGreater(float(self.prior.sigma_hat), 0.0, msg='The estimated slab standard deviation should be positive')

        # The spike weight is a probability
        self.assertGreater(float(self.prior.pi_0_hat), 0.0, msg='The estimated spike weight should be positive')
        self.assertLess(float(self.prior.pi_0_hat), 1.0, msg='The estimated spike weight should be below one')

    def test_fit_recovers_the_marginal_maximum_likelihood_estimate(self):

        mu_mle, sigma_mle, pi_0_mle = self.mle

        # The optimizer is checked against an independent solution of the same problem, so
        # the residual here is its own convergence tolerance rather than sampling noise
        self.assertAlmostEqual(float(self.prior.mu_hat), mu_mle, delta=5E-2, msg='The estimated slab mean is not the marginal maximum likelihood estimate')
        self.assertAlmostEqual(float(self.prior.sigma_hat), sigma_mle, delta=5E-2, msg='The estimated slab standard deviation is not the marginal maximum likelihood estimate')
        self.assertAlmostEqual(float(self.prior.pi_0_hat), pi_0_mle, delta=5E-2, msg='The estimated spike weight is not the marginal maximum likelihood estimate')

    def test_fit_is_close_to_the_truth(self):

        # The split between a spike and a slab of comparable width to the noise is only
        # weakly identified, so the estimate is compared to the truth in units of its own
        # standard error rather than on an absolute scale
        self.assertLess(abs(float(self.prior.mu_hat) - self.mu), 4 * self.prior.mu_se, msg='The estimated slab mean is not close enough')
        self.assertLess(abs(float(self.prior.sigma_hat) - self.sigma), 4 * self.prior.sigma_se, msg='The estimated slab standard deviation is not close enough')
        self.assertLess(abs(float(self.prior.pi_0_hat) - self.pi_0), 4 * self.prior.pi_0_se, msg='The estimated spike weight is not close enough')

    def test_fit_standard_errors(self):

        for standard_error in [self.prior.mu_se, self.prior.sigma_se, self.prior.pi_0_se]:
            self.assertIsNotNone(standard_error, msg='A converged fit should report standard errors')
            self.assertTrue(np.isfinite(standard_error), msg='A standard error is not finite')
            self.assertGreater(standard_error, 0.0, msg='A standard error should be positive')

    def test_fit_returns_diagnostics_when_asked(self):

        # The diagnostics are per iteration, which is one minibatch, so an epoch
        # contributes one entry per batch rather than a single entry
        batch_size = 250
        steps_per_epoch = (self.m + batch_size - 1) // batch_size
        lr = 1E-2

        prior = SpikeAndSlabNormalPrior(self.m, int_points=self.int_points, T=self.T)
        converged, sgd_diagnostics = prior.fit(
            self.log_likelihood, batch_size=batch_size, lr=lr, max_epochs=500,
            diagnostics=True, verbose=False
        )

        self.assertTrue(converged, msg='The fitting procedure did not converge')

        iterations = len(sgd_diagnostics.loss)

        self.assertEqual(iterations % steps_per_epoch, 0, msg='The diagnostics should cover whole epochs')

        # This prior holds no markers back, so it has no validation loss to report
        self.assertIsNone(sgd_diagnostics.val_loss, msg='A fit with no held-out markers should report no validation loss')

        # The convergence checks are indexed by check rather than by iteration
        check_fields = ('decrement', 'decrement_epoch')

        for name, value in vars(sgd_diagnostics).items():
            if value is None or name in check_fields:
                continue

            self.assertEqual(len(value), iterations, msg=f'{name} does not have one entry per iteration')
            self.assertTrue(np.all(np.isfinite(np.asarray(value))), msg=f'{name} is not finite')

        # Convergence is judged every check_every epochs, and the fit stops at the first
        # check that finds the decrement inside the tolerance
        decrement = np.asarray(sgd_diagnostics.decrement)
        decrement_epoch = np.asarray(sgd_diagnostics.decrement_epoch)

        self.assertEqual(len(decrement_epoch), len(decrement), msg='Every check should record the epoch it was made after')
        self.assertTrue(np.all(decrement_epoch % 25 == 0), msg='The checks should fall on multiples of check_every')
        self.assertLess(float(decrement[-1]), 0.1, msg='A converged fit should end inside the tolerance')
        # An early check can be missing rather than large, since the information need not be
        # positive definite far from the optimum, and that fails the tolerance as it should
        self.assertFalse(np.any(decrement[:-1] < 0.1), msg='The fit should have stopped at the first check inside the tolerance')

        # The history is on the unconstrained scale the optimizer works with, so its norm
        # is the reported parameter norm
        self.assertEqual(sgd_diagnostics.params.shape, (iterations, 3), msg='The parameter history should have one row per iteration')
        self.assertTrue(np.allclose(np.linalg.norm(np.asarray(sgd_diagnostics.params), axis=-1), np.asarray(sgd_diagnostics.param_norm)), msg='The parameter norm should be the norm of the parameter history')

        self.assertAlmostEqual(float(sgd_diagnostics.learning_rate[0]), lr, places=10, msg='The first iteration should use the requested learning rate')
        self.assertLess(float(sgd_diagnostics.learning_rate[-1]), lr, msg='The learning rate should decay')
        self.assertTrue(np.all(np.asarray(sgd_diagnostics.step_norm) > 0.0), msg='Every iteration should move the parameters')

    def test_fit_returns_diagnostics_without_convergence(self):

        # A fit that ran out of epochs is the one worth inspecting, so the diagnostics come
        # back even though the estimates do not
        prior = SpikeAndSlabNormalPrior(self.m, int_points=self.int_points, T=self.T)
        converged, sgd_diagnostics = prior.fit(
            self.log_likelihood, batch_size=self.m, max_epochs=3, diagnostics=True, verbose=False
        )

        self.assertFalse(converged, msg='Three epochs should not converge')
        self.assertIsNone(prior.theta_hat, msg='An unconverged fit should not store estimates')
        self.assertEqual(len(sgd_diagnostics.loss), 3, msg='One full batch per epoch should give one iteration per epoch')

    def test_fit_without_convergence_stores_nothing(self):

        # The estimates and their standard errors are only meaningful at a stationary
        # point, so they are withheld when the optimizer runs out of epochs
        prior, converged = self.fitted_prior(max_epochs=1)

        self.assertFalse(converged, msg='A single epoch should not converge')

        self.assertIsNone(prior.theta_hat, msg='An unconverged fit should not store estimates')
        self.assertIsNone(prior.inv_obs_info, msg='An unconverged fit should not store standard errors')

    def test_fit_is_invariant_to_a_per_gene_offset(self):

        # Curves only have to be correct up to a per-gene additive constant, so shifting
        # each one by a different amount cannot move the fit
        offset_prior, converged = self.fitted_prior(log_f=self.log_likelihood_offset)

        self.assertTrue(converged, msg='The fit did not converge on offset curves')
        self.assertAlmostEqual(float(offset_prior.mu_hat), float(self.prior.mu_hat), places=8, msg='A per-gene offset moved the estimated slab mean')
        self.assertAlmostEqual(float(offset_prior.sigma_hat), float(self.prior.sigma_hat), places=8, msg='A per-gene offset moved the estimated slab standard deviation')
        self.assertAlmostEqual(float(offset_prior.pi_0_hat), float(self.prior.pi_0_hat), places=8, msg='A per-gene offset moved the estimated spike weight')

    def test_fit_is_reproducible(self):

        first, _ = self.fitted_prior()

        self.assertAlmostEqual(float(first.mu_hat), float(self.prior.mu_hat), places=12, msg='The fit is not reproducible from a seed')
        self.assertAlmostEqual(float(first.pi_0_hat), float(self.prior.pi_0_hat), places=12, msg='The fit is not reproducible from a seed')


class TestSpikeAndSlabNormalPriorPosteriorInference(SpikeAndSlabNormalPriorTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior, _ = cls.fitted_prior()

    def test_posterior_info(self):

        self.summaries(self.prior)

        results = self.prior.posterior_info

        self.assertEqual(results.columns.tolist(), ['beta_pm', 'beta_ci_lb', 'beta_ci_ub', 'beta_lfdr', 'beta_lfsr', 'beta_q', 'beta_s'], msg='The posterior frame has the wrong columns')
        self.assertEqual(results.shape[0], self.m, msg='The posterior frame should have one row per marker')

        # The frame is lined up against the caller's own table by position, so every row
        # has to stay with the marker it came from
        np.testing.assert_allclose(results.beta_pm.values, np.asarray(self.prior.post_means), err_msg='The posterior means are out of order')
        np.testing.assert_allclose(results.beta_ci_lb.values, np.asarray(self.prior.ci_lb), err_msg='The lower bounds are out of order')
        np.testing.assert_allclose(results.beta_ci_ub.values, np.asarray(self.prior.ci_ub), err_msg='The upper bounds are out of order')
        np.testing.assert_allclose(results.beta_lfdr.values, np.asarray(self.prior.lfdr), err_msg='The local false discovery rates are out of order')
        np.testing.assert_allclose(results.beta_lfsr.values, np.asarray(self.prior.lfsr), err_msg='The local false sign rates are out of order')

    def test_posterior_info_before_posterior_inference(self):

        prior = SpikeAndSlabNormalPrior(self.m, int_points=self.int_points, T=self.T)

        self.assertIsNone(prior.posterior_info, msg='A prior should report no posterior frame until posterior inference')

    def test_posterior_inference_requires_a_fit(self):

        prior = SpikeAndSlabNormalPrior(self.m, int_points=self.int_points, T=self.T)

        with self.assertRaises(RuntimeError, msg='Posterior inference before fitting should raise'):
            prior.posterior_inference(self.log_likelihood)

    def test_posterior_inference(self):

        summaries = self.summaries(self.prior)

        self.assertEqual(len(summaries), 5, msg='Posterior inference should store five summaries')

        for summary in summaries:
            self.assertEqual(summary.shape, (self.m,), msg='A posterior summary has the wrong dimensions')
            self.assertTrue(np.all(np.isfinite(np.asarray(summary))), msg='A posterior summary is not finite')

    def test_posterior_inference_matches_the_conjugate_posterior(self):

        post_means, _, _, _, _ = self.summaries(self.prior)

        spike, mean, _ = self.conjugate_posterior(self.prior)

        # The spike contributes nothing to the mean, so the posterior mean is the slab
        # posterior mean scaled by the probability the marker belongs to the slab
        self.assertTrue(np.allclose(post_means, (1 - spike) * mean, atol=1E-4), msg='The posterior means do not match the conjugate posterior')

    def test_posterior_inference_is_damped_by_the_spike(self):

        post_means, _, _, _, _ = self.summaries(self.prior)

        _, mean, _ = self.conjugate_posterior(self.prior)

        # The spike drags every posterior mean towards zero relative to what the slab
        # alone would give, and never past it
        self.assertTrue(np.all(np.abs(np.asarray(post_means)) <= np.abs(mean) + 1E-8), msg='The spike should damp the slab posterior mean')
        self.assertTrue(np.all(np.asarray(post_means) * mean >= -1E-10), msg='The spike should not flip the sign of the slab posterior mean')

    def test_posterior_inference_is_monotone_in_the_observation(self):

        post_means, _, _, _, _ = self.summaries(self.prior)

        order = np.argsort(self.beta_hat)

        # A larger observation can only imply a larger posterior mean. Shrinkage towards
        # zero does not hold here, since the slab is not centered on zero
        self.assertTrue(np.all(np.diff(np.asarray(post_means)[order]) >= -1E-6), msg='The posterior mean is not increasing in the observation')

    def test_posterior_inference_credible_intervals(self):

        post_means, ci_lb, ci_ub, _, _ = self.summaries(self.prior)

        self.assertTrue(np.all(np.asarray(ci_lb) <= np.asarray(ci_ub)), msg='Credible interval lower bounds should be less than upper bounds')
        self.assertTrue(np.all(np.asarray(post_means) >= np.asarray(ci_lb)), msg='Posterior means should be greater than the lower bound')
        self.assertTrue(np.all(np.asarray(post_means) <= np.asarray(ci_ub)), msg='Posterior means should be smaller than the upper bound')

    def test_posterior_inference_credible_intervals_widen_with_coverage(self):

        _, narrow_lb, narrow_ub, _, _ = self.summaries(self.prior, ci_coverage=0.5)
        _, wide_lb, wide_ub, _, _ = self.summaries(self.prior, ci_coverage=0.99)

        self.assertTrue(np.all(np.asarray(wide_lb) <= np.asarray(narrow_lb)), msg='Wider coverage should not raise the lower bound')
        self.assertTrue(np.all(np.asarray(wide_ub) >= np.asarray(narrow_ub)), msg='Wider coverage should not lower the upper bound')

    def test_posterior_inference_narrow_intervals_can_exclude_the_mean(self):

        post_means, _, _, _, _ = self.summaries(self.prior)
        _, ci_lb, ci_ub, _, _ = self.summaries(self.prior, ci_coverage=0.5)

        spike, _, _ = self.conjugate_posterior(self.prior)

        outside = (np.asarray(post_means) > np.asarray(ci_ub)) | (np.asarray(post_means) < np.asarray(ci_lb))

        # Once the requested coverage is smaller than the spike, the interval collapses
        # onto zero while the mean is still pulled away by the slab, so the mean falls
        # outside it. This is a property of the posterior rather than a defect, and it is
        # why the containment above is only checked at the default coverage
        self.assertTrue(np.any(outside), msg='A coverage below the spike should produce intervals that exclude the mean')
        self.assertGreater(float(spike[outside].min()), 0.5, msg='Only markers with a large spike should have the mean outside a narrow interval')

    def test_posterior_inference_local_false_discovery_rate_matches_the_spike(self):

        _, _, _, lfdr, _ = self.summaries(self.prior)

        spike, _, _ = self.conjugate_posterior(self.prior)

        # The rate is the mass at zero, which is the probability the marker belongs to the
        # spike
        self.assertTrue(np.allclose(np.asarray(lfdr), spike, atol=1E-2), msg='The local false discovery rate does not match the spike of the conjugate posterior')

    def test_posterior_inference_local_false_sign_rate_matches_the_conjugate_posterior(self):

        _, _, _, _, lfsr = self.summaries(self.prior)

        spike, mean, sd = self.conjugate_posterior(self.prior)

        # The mass on either side of zero includes the whole spike, so the rate is bounded
        # below by the probability the marker belongs to it
        np_d = spike + (1 - spike) * sp.stats.norm.cdf(-mean / sd)
        nn_d = spike + (1 - spike) * sp.stats.norm.sf(-mean / sd)

        self.assertTrue(np.allclose(np.asarray(lfsr), np.minimum(np_d, nn_d), atol=1E-2), msg='The local false sign rate does not match the conjugate posterior')
        self.assertTrue(np.all(np.asarray(lfsr) >= spike - 1E-2), msg='The local false sign rate should include the spike')

    def test_posterior_inference_local_false_sign_rate(self):

        post_means, _, _, _, lfsr = self.summaries(self.prior)

        lfsr = np.asarray(lfsr)

        # The spike is shared by both densities, so unlike a prior without one this rate is
        # not bounded by one half
        self.assertTrue(np.all(lfsr >= 0.0), msg='The local false sign rate should be non-negative')
        self.assertTrue(np.all(lfsr <= 1.0 + 1E-8), msg='The local false sign rate should not exceed one')

        # A posterior further from zero is more certain of its sign
        magnitude = np.abs(np.asarray(post_means))
        far = magnitude > np.percentile(magnitude, 75)
        near = magnitude < np.percentile(magnitude, 25)

        self.assertLess(float(lfsr[far].mean()), float(lfsr[near].mean()), msg='Markers further from zero should be more certain of their sign')

    def test_posterior_inference_defaults_to_a_conservative_null(self):

        _, _, _, lfdr, lfsr = self.summaries(self.prior, use_pi_0_hat=False)
        _, _, _, fitted_lfdr, fitted_lfsr = self.summaries(self.prior)

        lfdr, lfsr = np.asarray(lfdr), np.asarray(lfsr)
        fitted_lfdr, fitted_lfsr = np.asarray(fitted_lfdr), np.asarray(fitted_lfsr)

        self.assertTrue(np.all(lfdr >= -1E-8) and np.all(lfdr <= 1.0 + 1E-8), msg='The local false discovery rate should be a probability')
        self.assertTrue(np.all(lfsr >= -1E-8) and np.all(lfsr <= 1.0 + 1E-8), msg='The local false sign rate should be a probability')

        # The null is weighted by one rather than by the smaller estimate, so neither rate
        # can come out below the one the fitted weight gives
        self.assertTrue(np.all(lfdr >= fitted_lfdr - 1E-3), msg='The default local false discovery rate should not be anti-conservative')
        self.assertTrue(np.all(lfsr >= fitted_lfsr - 1E-3), msg='The default local false sign rate should not be anti-conservative')

        self.assertGreater(float((lfdr - fitted_lfdr).max()), 1E-2, msg='The default should raise the local false discovery rate of at least one marker')

    def test_posterior_inference_conservative_null_matches_the_bound(self):

        _, _, _, lfdr, _ = self.summaries(self.prior, use_pi_0_hat=False)
        _, _, _, fitted_lfdr, _ = self.summaries(self.prior)

        # Only the numerator is reweighted, so the bounded rate is the fitted one divided
        # by the estimated null weight, capped at one
        expected = np.minimum(np.asarray(fitted_lfdr) / float(self.prior.pi_0_hat), 1.0)

        self.assertTrue(np.allclose(np.asarray(lfdr), expected, atol=2E-2), msg='The default local false discovery rate does not match the bound at one')

    def test_posterior_inference_conservative_shrinks_the_posterior_mean(self):

        post_means, ci_lb, ci_ub, lfdr, _ = self.summaries(self.prior, use_pi_0_hat=False)
        fitted_means, _, _, fitted_lfdr, _ = self.summaries(self.prior)

        post_means, fitted_means = np.asarray(post_means), np.asarray(fitted_means)
        lfdr, fitted_lfdr = np.asarray(lfdr), np.asarray(fitted_lfdr)

        self.assertTrue(np.all(np.asarray(ci_lb) <= np.asarray(ci_ub)), msg='Credible interval lower bounds should be less than upper bounds')
        self.assertTrue(np.all(np.abs(post_means) <= np.abs(fitted_means) + 1E-3), msg='Bounding the null should pull the posterior mean towards zero')

        # The null contributes no mass to the posterior mean and the non-null components
        # keep their fitted proportions, so the mean is only rescaled by the mass left over
        away = fitted_lfdr < 0.9
        expected = fitted_means[away] * (1 - lfdr[away]) / (1 - fitted_lfdr[away])

        self.assertTrue(np.allclose(post_means[away], expected, atol=2E-2), msg='The posterior mean is not the fitted one rescaled by the non-null mass')

    def test_posterior_inference_is_numerically_stable(self):

        # A curve can be offset by a very large constant, which would underflow if the
        # evidence were accumulated outside of log space
        prior, converged = self.fitted_prior(log_f=self.log_likelihood_offset)

        self.assertTrue(converged, msg='The fit did not converge on offset curves')

        post_means, ci_lb, ci_ub, _, _ = self.summaries(prior, log_f=self.log_likelihood_offset)

        self.assertFalse(np.isnan(np.asarray(post_means)).any(), msg='NaN values detected for extremely small log-likelihood values')
        self.assertTrue(np.all(np.asarray(ci_lb) <= np.asarray(ci_ub)), msg='Credible interval lower bounds should be less than upper bounds')
        self.assertTrue(np.all(np.asarray(post_means) >= np.asarray(ci_lb)), msg='Posterior means should be greater than the lower bound')
        self.assertTrue(np.all(np.asarray(post_means) <= np.asarray(ci_ub)), msg='Posterior means should be smaller than the upper bound')

        unshifted, _, _, _, _ = self.summaries(self.prior)

        self.assertTrue(np.allclose(post_means, unshifted, atol=1E-8), msg='A per-gene offset moved the posterior means')


class TestSpikeAndSlabNormalPriorLatentScale(SpikeAndSlabNormalPriorTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior, cls.converged = cls.fitted_prior(latent_omega=0.1)

    def test_fit(self):

        self.assertTrue(self.converged, msg='The fitting procedure did not converge on the latent scale')

        self.assertTrue(np.isfinite(float(self.prior.mu_hat)), msg='The estimated slab mean is not finite')
        self.assertGreater(float(self.prior.sigma_hat), 0.0, msg='The estimated slab standard deviation should be positive')
        self.assertGreater(float(self.prior.pi_0_hat), 0.0, msg='The estimated spike weight should be positive')
        self.assertLess(float(self.prior.pi_0_hat), 1.0, msg='The estimated spike weight should be below one')

        for standard_error in [self.prior.mu_se, self.prior.sigma_se, self.prior.pi_0_se]:
            self.assertTrue(np.isfinite(standard_error), msg='A standard error is not finite')

    def test_posterior_inference(self):

        post_means, ci_lb, ci_ub, _, lfsr = self.summaries(self.prior)

        self.assertTrue(np.all(np.isfinite(np.asarray(post_means))), msg='The posterior means are not finite')
        self.assertTrue(np.all(np.asarray(ci_lb) <= np.asarray(ci_ub)), msg='Credible interval lower bounds should be less than upper bounds')
        self.assertTrue(np.all(np.asarray(post_means) >= np.asarray(ci_lb)), msg='Posterior means should be greater than the lower bound')
        self.assertTrue(np.all(np.asarray(post_means) <= np.asarray(ci_ub)), msg='Posterior means should be smaller than the upper bound')

        self.assertTrue(np.all((np.asarray(lfsr) >= -1E-8) & (np.asarray(lfsr) <= 1.0 + 1E-8)), msg='The local false sign rate should be a probability')

    def test_differs_from_the_log_odds_scale(self):

        log_odds_prior, _ = self.fitted_prior()

        latent, *_ = self.summaries(self.prior)
        log_odds, *_ = self.summaries(log_odds_prior)

        # The slab is evaluated on the latent scale and corrected by the Jacobian of the
        # transform, so the posterior it implies is not the log-odds one
        self.assertGreater(float(np.abs(np.asarray(latent) - np.asarray(log_odds)).max()), 1E-2, msg='The latent scale should give a different posterior')


if __name__ == '__main__':

    unittest.main()
