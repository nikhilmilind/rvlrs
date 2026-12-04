import unittest

import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import scipy as sp

from rvlrs import SinhTrapezoidInfIntegrator
from rvlrs.inference import NormalPrior


class NormalPriorTestCase(unittest.TestCase):

    r'''A normal-normal fixture, whose posterior is available in closed form.

    The observations are drawn as $\hat{\beta}_i \sim \mathcal{N} (\beta_i, 1)$ with
    $\beta_i \sim \mathcal{N} (\mu, \sigma^2)$. Both the marginal maximum likelihood
    estimate of the prior and the posterior of every marker are then conjugate, so the
    fit and the posterior summaries can be checked against exact values rather than
    against a tolerance chosen by eye.
    '''

    @classmethod
    def setUpClass(cls):

        cls.generator = np.random.default_rng(42)

        cls.int_points = 200
        cls.T = 3

        cls.m = 1000
        cls.mu = -0.5
        cls.sigma = 0.8
        cls.se = 1.0

        cls.beta = cls.generator.normal(cls.mu, cls.sigma, cls.m)
        cls.beta_hat = cls.generator.normal(cls.beta, cls.se)

        # The likelihood is indexed by a traced gene mask during fitting, so the
        # observations have to be a `jax` array rather than a `numpy` one
        cls.beta_hat_jnp = jnp.asarray(cls.beta_hat)

        # A per-gene offset, which the log evidence should be invariant to
        cls.offset = jnp.asarray(cls.generator.normal(0.0, 500.0, cls.m))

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
    def fitted_prior(cls, log_f=None, latent_omega=None):

        prior = NormalPrior(cls.m, latent_omega=latent_omega, int_points=cls.int_points, T=cls.T)
        converged = prior.fit(
            log_f if log_f is not None else cls.log_likelihood,
            verbose=False
        )

        return prior, converged

    def summaries(self, prior, log_f=None):

        prior.posterior_inference(
            log_f if log_f is not None else self.log_likelihood,
            ci_low=-8, ci_high=8, ci_points=2001
        )

        return prior.post_means, prior.ci_lb, prior.ci_ub, prior.lfdr, prior.lfsr

    def conjugate_posterior(self, prior):

        # The posterior of a normal observation under a normal prior, at the parameters
        # the fit actually landed on
        mu_hat = float(prior.mu_hat)
        sigma_hat = float(prior.sigma_hat)

        precision = 1 / self.se**2 + 1 / sigma_hat**2
        mean = (self.beta_hat / self.se**2 + mu_hat / sigma_hat**2) / precision

        return mean, np.sqrt(1 / precision)


class TestNormalPriorInit(NormalPriorTestCase):

    def test_init(self):

        prior = NormalPrior(self.m, int_points=self.int_points, T=self.T)

        self.assertEqual(prior.m, self.m, msg='The number of markers was not retained')
        self.assertIsNone(prior.omega, msg='The prior should default to the log-odds scale')

        self.assertIsInstance(prior.integrator, SinhTrapezoidInfIntegrator)
        self.assertEqual(prior.integrator.N, self.int_points, msg='The integration points were not passed to the integrator')

        # Nothing is estimated on construction
        self.assertIsNone(prior.theta_hat, msg='The parameters should not be set on construction')
        self.assertIsNone(prior.inv_obs_info, msg='The observed information should not be set on construction')

    def test_init_passes_keywords_to_the_integrator(self):

        prior = NormalPrior(self.m, int_points=self.int_points, T=5)

        self.assertAlmostEqual(prior.integrator.T, 5, places=10, msg='The half-width was not passed to the integrator')

    def test_init_on_the_latent_scale(self):

        prior = NormalPrior(self.m, latent_omega=0.1, int_points=self.int_points, T=self.T)

        self.assertAlmostEqual(prior.omega, 0.1, places=10, msg='The prevalence was not retained')


class TestNormalPriorFit(NormalPriorTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior, cls.converged = cls.fitted_prior()

    def test_fit(self):

        self.assertTrue(self.converged, msg='The fitting procedure did not converge')

        # The estimate is compared to the truth in units of its own standard error, since
        # this one realization of the data is itself a couple of standard errors out
        self.assertLess(abs(float(self.prior.mu_hat) - self.mu), 4 * self.prior.mu_se, msg='The estimated mean is not close enough')
        self.assertLess(abs(float(self.prior.sigma_hat) - self.sigma), 4 * self.prior.sigma_se, msg='The estimated standard deviation is not close enough')

        self.assertLessEqual(self.prior.mu_se, 0.1, msg='The standard error is too large')
        self.assertLessEqual(self.prior.sigma_se, 0.1, msg='The standard error is too large')

    def test_fit_returns_diagnostics_when_asked(self):

        # The diagnostics are per iteration, which is one minibatch, so an epoch
        # contributes one entry per batch rather than a single entry
        batch_size = 250
        steps_per_epoch = (self.m + batch_size - 1) // batch_size

        prior = NormalPrior(self.m, int_points=self.int_points, T=self.T)
        converged, sgd_diagnostics = prior.fit(
            self.log_likelihood, batch_size=batch_size, lr=1E-2,
            diagnostics=True, verbose=False
        )

        self.assertTrue(converged, msg='The fitting procedure did not converge')

        iterations = len(sgd_diagnostics.loss)

        self.assertEqual(iterations % steps_per_epoch, 0, msg='The diagnostics should cover whole epochs')
        self.assertGreater(iterations, 0, msg='The diagnostics should cover at least one iteration')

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

        # The history is on the scale the optimizer works with, so it starts at the
        # requested initial values and its norm is the reported parameter norm
        self.assertEqual(sgd_diagnostics.params.shape, (iterations, 2), msg='The parameter history should have one row of two parameters per iteration')
        self.assertTrue(np.allclose(sgd_diagnostics.params[0], [0.0, np.log(0.1)]), msg='The history should start at the initial parameters')
        self.assertTrue(np.allclose(np.linalg.norm(np.asarray(sgd_diagnostics.params), axis=-1), np.asarray(sgd_diagnostics.param_norm)), msg='The parameter norm should be the norm of the parameter history')

        # The last row is where the final iteration started, so it is one step short of the
        # fit rather than equal to it
        self.assertAlmostEqual(float(sgd_diagnostics.params[-1, 0]), float(prior.mu_hat), delta=1E-2, msg='The history should end near the fitted mean')
        self.assertAlmostEqual(float(np.exp(sgd_diagnostics.params[-1, 1])), float(prior.sigma_hat), delta=1E-2, msg='The history should end near the fitted standard deviation')

        # The schedule starts at the requested learning rate and decays from there, and
        # the optimizer takes a step of its own at every iteration
        self.assertAlmostEqual(float(sgd_diagnostics.learning_rate[0]), 1E-2, places=10, msg='The first iteration should use the requested learning rate')
        self.assertLess(float(sgd_diagnostics.learning_rate[-1]), 1E-2, msg='The learning rate should decay')
        self.assertTrue(np.all(np.asarray(sgd_diagnostics.step_norm) > 0.0), msg='Every iteration should move the parameters')
        self.assertTrue(np.all(np.asarray(sgd_diagnostics.grad_norm) > 0.0), msg='Every iteration should have a gradient')

    def test_fit_returns_diagnostics_without_convergence(self):

        # A fit that ran out of epochs is the one worth inspecting, so the diagnostics come
        # back even though the estimates do not
        prior = NormalPrior(self.m, int_points=self.int_points, T=self.T)
        converged, sgd_diagnostics = prior.fit(
            self.log_likelihood, batch_size=self.m, max_epochs=3, diagnostics=True, verbose=False
        )

        self.assertFalse(converged, msg='Three epochs should not converge')
        self.assertIsNone(prior.theta_hat, msg='An unconverged fit should not store estimates')
        self.assertEqual(len(sgd_diagnostics.loss), 3, msg='One full batch per epoch should give one iteration per epoch')

    def test_fit_without_convergence_stores_nothing(self):

        # The estimates and their standard errors are only meaningful at a stationary
        # point, so they are withheld when the optimizer runs out of epochs
        prior = NormalPrior(self.m, int_points=self.int_points, T=self.T)
        converged = prior.fit(self.log_likelihood, max_epochs=1, verbose=False)

        self.assertFalse(converged, msg='A single epoch should not converge')
        self.assertIsNone(prior.theta_hat, msg='An unconverged fit should not store estimates')
        self.assertIsNone(prior.inv_obs_info, msg='An unconverged fit should not store standard errors')

    def test_fit_recovers_the_marginal_maximum_likelihood_estimate(self):

        # Marginally the observations are normal with variance sigma^2 + se^2, so the
        # maximum likelihood estimate of the prior is available in closed form. The
        # residual here is the convergence tolerance of the optimizer, not sampling noise
        mu_mle = self.beta_hat.mean()
        sigma_mle = np.sqrt(max(self.beta_hat.var() - self.se**2, 0.0))

        self.assertAlmostEqual(float(self.prior.mu_hat), mu_mle, delta=1E-2, msg='The estimated mean is not the marginal maximum likelihood estimate')
        self.assertAlmostEqual(float(self.prior.sigma_hat), sigma_mle, delta=1E-2, msg='The estimated standard deviation is not the marginal maximum likelihood estimate')

    def test_fit_standard_errors_scale_with_the_sample_size(self):

        # The standard error of the mean of a normal marginal is known, and the observed
        # information should reproduce it
        expected = np.sqrt(self.sigma**2 + self.se**2) / np.sqrt(self.m)

        self.assertAlmostEqual(self.prior.mu_se, expected, delta=0.2 * expected, msg='The standard error of the mean is far from its expected size')

    def test_fit_is_invariant_to_a_per_gene_offset(self):

        # Curves only have to be correct up to a per-gene additive constant, so shifting
        # each one by a different amount cannot move the fit
        offset_prior, converged = self.fitted_prior(log_f=self.log_likelihood_offset)

        self.assertTrue(converged, msg='The fit did not converge on offset curves')
        self.assertAlmostEqual(float(offset_prior.mu_hat), float(self.prior.mu_hat), places=8, msg='A per-gene offset moved the estimated mean')
        self.assertAlmostEqual(float(offset_prior.sigma_hat), float(self.prior.sigma_hat), places=8, msg='A per-gene offset moved the estimated standard deviation')

    def test_fit_is_reproducible(self):

        first, _ = self.fitted_prior()
        second, _ = self.fitted_prior()

        self.assertAlmostEqual(float(first.mu_hat), float(second.mu_hat), places=12, msg='The fit is not reproducible from a seed')
        self.assertAlmostEqual(float(first.sigma_hat), float(second.sigma_hat), places=12, msg='The fit is not reproducible from a seed')


class TestNormalPriorPosteriorInference(NormalPriorTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior, _ = cls.fitted_prior()

    def test_posterior_info(self):

        self.summaries(self.prior)

        results = self.prior.posterior_info

        self.assertEqual(results.columns.tolist(), ['beta_pm', 'beta_ci_lb', 'beta_ci_ub', 'beta_lfsr', 'beta_s'], msg='The posterior frame has the wrong columns')
        self.assertEqual(results.shape[0], self.m, msg='The posterior frame should have one row per marker')

        # The frame is lined up against the caller's own table by position, so every row
        # has to stay with the marker it came from
        np.testing.assert_allclose(results.beta_pm.values, np.asarray(self.prior.post_means), err_msg='The posterior means are out of order')
        np.testing.assert_allclose(results.beta_ci_lb.values, np.asarray(self.prior.ci_lb), err_msg='The lower bounds are out of order')
        np.testing.assert_allclose(results.beta_ci_ub.values, np.asarray(self.prior.ci_ub), err_msg='The upper bounds are out of order')
        np.testing.assert_allclose(results.beta_lfsr.values, np.asarray(self.prior.lfsr), err_msg='The local false sign rates are out of order')

    def test_posterior_info_before_posterior_inference(self):

        prior = NormalPrior(self.m, int_points=self.int_points, T=self.T)

        self.assertIsNone(prior.posterior_info, msg='A prior should report no posterior frame until posterior inference')

    def test_posterior_inference_requires_a_fit(self):

        prior = NormalPrior(self.m, int_points=self.int_points, T=self.T)

        with self.assertRaises(RuntimeError, msg='Posterior inference before fitting should raise'):
            prior.posterior_inference(self.log_likelihood)

    def test_posterior_inference(self):

        summaries = self.summaries(self.prior)

        self.assertEqual(len(summaries), 5, msg='Posterior inference should store five summaries')

        # The fourth summary is the local false discovery rate, which this prior does not
        # report, since it has no null component
        post_means, ci_lb, ci_ub, lfdr, lfsr = summaries

        self.assertIsNone(lfdr, msg='A prior without a null component should report no local false discovery rate')

        for summary in [post_means, ci_lb, ci_ub, lfsr]:
            self.assertEqual(summary.shape, (self.m,), msg='A posterior summary has the wrong dimensions')
            self.assertTrue(np.all(np.isfinite(np.asarray(summary))), msg='A posterior summary is not finite')

    def test_posterior_inference_matches_the_conjugate_posterior(self):

        post_means, ci_lb, ci_ub, _, _ = self.summaries(self.prior)

        mean, sd = self.conjugate_posterior(self.prior)
        quantile = sp.stats.norm.ppf(0.975)

        self.assertTrue(np.allclose(post_means, mean, atol=1E-4), msg='The posterior means do not match the conjugate posterior')

        # The bounds are read off an empirical cumulative density on a bounded grid, so
        # they are only accurate to about the spacing of that grid
        self.assertTrue(np.allclose(ci_lb, mean - quantile * sd, atol=1E-2), msg='The lower bounds do not match the conjugate posterior')
        self.assertTrue(np.allclose(ci_ub, mean + quantile * sd, atol=1E-2), msg='The upper bounds do not match the conjugate posterior')

    def test_posterior_inference_shrinks_towards_the_prior_mean(self):

        post_means, _, _, _, _ = self.summaries(self.prior)

        post_means = np.asarray(post_means)
        mu_hat = float(self.prior.mu_hat)

        self.assertTrue(np.all(post_means[post_means > mu_hat] <= self.beta_hat[post_means > mu_hat]), msg='Shrinkage should occur towards the prior mean')
        self.assertTrue(np.all(post_means[post_means < mu_hat] >= self.beta_hat[post_means < mu_hat]), msg='Shrinkage should occur towards the prior mean')

        # Shrinkage never crosses the prior mean, and never moves away from it
        self.assertTrue(np.all(np.abs(post_means - mu_hat) <= np.abs(self.beta_hat - mu_hat) + 1E-8), msg='Posterior means should lie between the observation and the prior mean')

    def test_posterior_inference_credible_intervals(self):

        post_means, ci_lb, ci_ub, _, _ = self.summaries(self.prior)

        self.assertTrue(np.all(np.asarray(ci_lb) <= np.asarray(ci_ub)), msg='Credible interval lower bounds should be less than upper bounds')
        self.assertTrue(np.all(np.asarray(post_means) >= np.asarray(ci_lb)), msg='Posterior means should be greater than the lower bound')
        self.assertTrue(np.all(np.asarray(post_means) <= np.asarray(ci_ub)), msg='Posterior means should be smaller than the upper bound')

    def test_posterior_inference_credible_intervals_widen_with_coverage(self):

        self.prior.posterior_inference(self.log_likelihood, ci_coverage=0.5, ci_low=-8, ci_high=8, ci_points=2001)
        narrow_lb, narrow_ub = self.prior.ci_lb, self.prior.ci_ub

        self.prior.posterior_inference(self.log_likelihood, ci_coverage=0.99, ci_low=-8, ci_high=8, ci_points=2001)
        wide_lb, wide_ub = self.prior.ci_lb, self.prior.ci_ub

        self.assertTrue(np.all(np.asarray(wide_lb) < np.asarray(narrow_lb)), msg='Wider coverage should lower the lower bound')
        self.assertTrue(np.all(np.asarray(wide_ub) > np.asarray(narrow_ub)), msg='Wider coverage should raise the upper bound')

    def test_posterior_inference_credible_intervals_cover_the_truth(self):

        _, ci_lb, ci_ub, _, _ = self.summaries(self.prior)

        covered = np.mean((self.beta >= np.asarray(ci_lb)) & (self.beta <= np.asarray(ci_ub)))

        # The intervals are calibrated when the prior is correct, which it is here up to
        # the estimation of its two parameters
        self.assertAlmostEqual(float(covered), 0.95, delta=0.03, msg='The credible intervals are not calibrated')

    def test_posterior_inference_reports_no_local_false_discovery_rate(self):

        _, _, _, lfdr, _ = self.summaries(self.prior)

        # This prior has no null component, so there is no mass at zero to report
        self.assertIsNone(lfdr, msg='A prior without a null component should report no local false discovery rate')

    def test_posterior_inference_local_false_sign_rate_matches_the_conjugate_posterior(self):

        _, _, _, _, lfsr = self.summaries(self.prior)

        mean, sd = self.conjugate_posterior(self.prior)

        # The prior is conjugate, so the mass on either side of zero is a normal tail and
        # the rate is the smaller of the two
        expected = np.minimum(sp.stats.norm.cdf(-mean / sd), sp.stats.norm.sf(-mean / sd))

        self.assertTrue(np.allclose(np.asarray(lfsr), expected, atol=1E-2), msg='The local false sign rate does not match the conjugate posterior')

    def test_posterior_inference_local_false_sign_rate(self):

        post_means, _, _, _, lfsr = self.summaries(self.prior)

        lfsr = np.asarray(lfsr)

        # The rate is the smaller of the two masses on either side of zero, which overlap
        # on the cell that straddles it, so it can exceed one half by at most that mass
        ci_grid_delta = 16 / 2000

        self.assertTrue(np.all(lfsr <= 0.5 + ci_grid_delta), msg='The local false sign rate should not exceed one half')

        # A posterior further from zero is more certain of its sign
        post_means = np.asarray(post_means)
        far = np.abs(post_means) > np.percentile(np.abs(post_means), 75)
        near = np.abs(post_means) < np.percentile(np.abs(post_means), 25)

        self.assertLess(float(lfsr[far].mean()), float(lfsr[near].mean()), msg='Markers further from zero should be more certain of their sign')

    def test_posterior_inference_is_numerically_stable(self):

        # A curve can be offset by a very large negative constant, which would underflow
        # if the evidence were accumulated outside of log space
        prior, converged = self.fitted_prior(log_f=self.log_likelihood_offset)

        self.assertTrue(converged, msg='The fit did not converge on offset curves')

        post_means, ci_lb, ci_ub, _, _ = self.summaries(prior, log_f=self.log_likelihood_offset)

        self.assertFalse(np.isnan(np.asarray(post_means)).any(), msg='NaN values detected for extremely small log-likelihood values')
        self.assertTrue(np.all(np.asarray(ci_lb) <= np.asarray(ci_ub)), msg='Credible interval lower bounds should be less than upper bounds')
        self.assertTrue(np.all(np.asarray(post_means) >= np.asarray(ci_lb)), msg='Posterior means should be greater than the lower bound')
        self.assertTrue(np.all(np.asarray(post_means) <= np.asarray(ci_ub)), msg='Posterior means should be smaller than the upper bound')

        # And the summaries are the same ones the unshifted curves give
        unshifted, _, _, _, _ = self.summaries(self.prior)

        self.assertTrue(np.allclose(post_means, unshifted, atol=1E-8), msg='A per-gene offset moved the posterior means')


class TestNormalPriorLatentScale(NormalPriorTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.omega = 0.1
        cls.prior, cls.converged = cls.fitted_prior(latent_omega=cls.omega)

    def test_fit(self):

        self.assertTrue(self.converged, msg='The fitting procedure did not converge on the latent scale')

        self.assertTrue(np.isfinite(float(self.prior.mu_hat)), msg='The estimated mean is not finite')
        self.assertGreater(float(self.prior.sigma_hat), 0.0, msg='The estimated standard deviation should be positive')

        self.assertTrue(np.isfinite(self.prior.mu_se), msg='The standard error of the mean is not finite')
        self.assertTrue(np.isfinite(self.prior.sigma_se), msg='The standard error of the standard deviation is not finite')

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

        # The prior is placed on the latent scale and corrected by the Jacobian of the
        # transform, so the posterior it implies is not the log-odds one
        self.assertGreater(float(np.abs(np.asarray(latent) - np.asarray(log_odds)).max()), 1E-2, msg='The latent scale should give a different posterior')


if __name__ == '__main__':

    unittest.main()
