import unittest

import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import scipy as sp

from rvlrs import SinhTrapezoidInfIntegrator
from rvlrs.inference import LinearPrior, NormalPrior


class LinearPriorTestCase(unittest.TestCase):

    r'''A fixture whose prior mean is a linear function of marker-level covariates.

    The effect sizes are drawn as $\beta_i \sim \mathcal{N} (\mathbf{x}_i^\top
    \bm{\upkappa}, \sigma^2)$ with normal observations around them, so the design matrix
    holds an intercept, a continuous covariate, and a binary annotation.

    Marginally the observations are $\hat{\beta}_i \sim \mathcal{N} (\mathbf{x}_i^\top
    \bm{\upkappa}, \sigma^2 + s^2)$, which is an ordinary linear regression with a known
    error floor. The maximum likelihood estimate, its standard errors, and every posterior
    summary are therefore available in closed form.
    '''

    @classmethod
    def setUpClass(cls):

        cls.generator = np.random.default_rng(42)

        cls.int_points = 200
        cls.T = 3

        cls.m = 2000
        cls.kappa = np.array([-0.4, 0.6, -0.25])
        cls.sigma = 0.7
        cls.se = 1.0

        constraint = cls.generator.normal(0.0, 1.0, cls.m)
        annotation = cls.generator.binomial(1, 0.3, cls.m)

        cls.design = np.column_stack((np.ones(cls.m), constraint, annotation))
        cls.p = cls.design.shape[1]
        cls.X = jnp.asarray(cls.design)

        cls.beta = cls.generator.normal(cls.design @ cls.kappa, cls.sigma)
        cls.beta_hat = cls.generator.normal(cls.beta, cls.se)

        # The likelihood is indexed by a traced gene mask during fitting, so the
        # observations have to be a `jax` array rather than a `numpy` one
        cls.beta_hat_jnp = jnp.asarray(cls.beta_hat)

        # A per-gene offset, which the log evidence should be invariant to
        cls.offset = jnp.asarray(cls.generator.normal(0.0, 500.0, cls.m))

        cls.kappa_mle, cls.sigma_mle, cls.kappa_se_reference = cls.regression_reference()

    @classmethod
    def regression_reference(cls):

        # The marginal model is a linear regression whose residual variance is the prior
        # variance plus the observation variance, so the estimates are ordinary least
        # squares and the standard errors follow from the usual formula
        kappa = np.linalg.lstsq(cls.design, cls.beta_hat, rcond=None)[0]

        residual = cls.beta_hat - cls.design @ kappa
        sigma = np.sqrt(max(residual.var() - cls.se**2, 0.0))

        standard_error = np.sqrt(np.diag(np.linalg.inv(cls.design.T @ cls.design)) * (sigma**2 + cls.se**2))

        return kappa, sigma, standard_error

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
    def fitted_prior(cls, log_f=None, X=None, latent_omega=None, max_epochs=1000, **kwargs):

        prior = LinearPrior(
            cls.m, latent_omega=latent_omega, int_points=cls.int_points, T=cls.T
        )
        converged = prior.fit(
            log_f if log_f is not None else cls.log_likelihood,
            cls.X if X is None else X,
            max_epochs=max_epochs, verbose=False, **kwargs
        )

        return prior, converged

    def summaries(self, prior, log_f=None, X=None, ci_coverage=0.95):

        prior.posterior_inference(
            log_f if log_f is not None else self.log_likelihood,
            self.X if X is None else X,
            ci_coverage=ci_coverage, ci_low=-10, ci_high=10, ci_points=4001
        )

        return prior.post_means, prior.ci_lb, prior.ci_ub, prior.lfdr, prior.lfsr

    def conjugate_posterior(self, prior, X=None):

        # A normal prior whose mean varies by marker is still conjugate, so the posterior
        # is normal with a shared variance and a per-marker mean
        kappa = np.asarray(prior.kappa_hat)
        sigma = float(prior.sigma_hat)

        design = self.design if X is None else np.asarray(X)

        variance = 1 / (1 / self.se**2 + 1 / sigma**2)
        mean = variance * (self.beta_hat / self.se**2 + (design @ kappa) / sigma**2)

        return mean, np.sqrt(variance)


class TestLinearPriorInit(LinearPriorTestCase):

    def test_init(self):

        prior = LinearPrior(self.m, int_points=self.int_points, T=self.T)

        self.assertEqual(prior.m, self.m, msg='The number of markers was not retained')
        self.assertIsNone(prior.omega, msg='The prior should default to the log-odds scale')

        self.assertIsInstance(prior.integrator, SinhTrapezoidInfIntegrator)
        self.assertEqual(prior.integrator.N, self.int_points, msg='The integration points were not passed to the integrator')

        # Nothing is estimated on construction
        self.assertIsNone(prior.theta_hat, msg='The parameters should not be set on construction')

    def test_init_passes_keywords_to_the_integrator(self):

        prior = LinearPrior(self.m, int_points=self.int_points, T=5)

        self.assertAlmostEqual(prior.integrator.T, 5, places=10, msg='The half-width was not passed to the integrator')

    def test_init_on_the_latent_scale(self):

        prior = LinearPrior(self.m, latent_omega=0.1, int_points=self.int_points, T=self.T)

        self.assertAlmostEqual(prior.omega, 0.1, places=10, msg='The prevalence was not retained')


class TestLinearPriorFit(LinearPriorTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior, cls.converged = cls.fitted_prior()

    def test_fit(self):

        self.assertTrue(self.converged, msg='The fitting procedure did not converge')

        self.assertEqual(self.prior.kappa_hat.shape, (self.p,), msg='There should be one coefficient per column of the design matrix')
        self.assertTrue(np.all(np.isfinite(np.asarray(self.prior.kappa_hat))), msg='The coefficients are not finite')
        self.assertGreater(float(self.prior.sigma_hat), 0.0, msg='The estimated standard deviation should be positive')

    def test_fit_recovers_the_least_squares_estimate(self):

        # The residual here is the convergence tolerance of the optimizer rather than
        # sampling noise, since both quantities describe the same realization
        self.assertTrue(np.allclose(self.prior.kappa_hat, self.kappa_mle, atol=1E-2), msg='The coefficients are not the least squares estimate')
        self.assertAlmostEqual(float(self.prior.sigma_hat), self.sigma_mle, delta=1E-2, msg='The standard deviation is not the marginal maximum likelihood estimate')

    def test_fit_is_close_to_the_truth(self):

        # The estimates are compared to the truth in units of their own standard errors
        for index in range(self.p):
            self.assertLess(
                abs(float(self.prior.kappa_hat[index]) - self.kappa[index]),
                4 * float(self.prior.kappa_se[index]),
                msg='An estimated coefficient is not close enough'
            )

        self.assertLess(abs(float(self.prior.sigma_hat) - self.sigma), 4 * self.prior.sigma_se, msg='The estimated standard deviation is not close enough')

    def test_fit_standard_errors_match_the_regression(self):

        # The observed information of the marginal model is the least squares information,
        # so the standard errors have a closed form to compare against
        self.assertEqual(self.prior.kappa_se.shape, (self.p,), msg='There should be one standard error per coefficient')
        self.assertTrue(np.allclose(self.prior.kappa_se, self.kappa_se_reference, rtol=5E-2), msg='The coefficient standard errors do not match the regression')

        self.assertTrue(np.isfinite(self.prior.sigma_se), msg='The standard error of the standard deviation is not finite')
        self.assertGreater(self.prior.sigma_se, 0.0, msg='The standard error of the standard deviation should be positive')

    def test_fit_returns_diagnostics_when_asked(self):

        # The diagnostics are per iteration, which is one minibatch, so an epoch
        # contributes one entry per batch rather than a single entry
        batch_size = 250
        steps_per_epoch = (self.m + batch_size - 1) // batch_size

        prior = LinearPrior(self.m, int_points=self.int_points, T=self.T)
        converged, sgd_diagnostics = prior.fit(
            self.log_likelihood, self.X, batch_size=batch_size, max_epochs=1000,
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
        self.assertEqual(sgd_diagnostics.params.shape, (iterations, self.p + 1), msg='The parameter history should have one row per iteration')
        self.assertTrue(np.allclose(np.linalg.norm(np.asarray(sgd_diagnostics.params), axis=-1), np.asarray(sgd_diagnostics.param_norm)), msg='The parameter norm should be the norm of the parameter history')

        self.assertAlmostEqual(float(sgd_diagnostics.learning_rate[0]), 1E-2, places=10, msg='The first iteration should use the requested learning rate')
        self.assertLess(float(sgd_diagnostics.learning_rate[-1]), 1E-2, msg='The learning rate should decay')
        self.assertTrue(np.all(np.asarray(sgd_diagnostics.step_norm) > 0.0), msg='Every iteration should move the parameters')

    def test_fit_returns_diagnostics_without_convergence(self):

        # A fit that ran out of epochs is the one worth inspecting, so the diagnostics come
        # back even though the estimates do not
        prior = LinearPrior(self.m, int_points=self.int_points, T=self.T)
        converged, sgd_diagnostics = prior.fit(
            self.log_likelihood, self.X, batch_size=self.m, max_epochs=3, diagnostics=True, verbose=False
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

    def test_fit_accepts_an_initial_guess(self):

        # A starting point near the answer has to reach the same place as the default one,
        # which begins at the origin
        prior, converged = self.fitted_prior(init_kappa=jnp.asarray(self.kappa_mle))

        self.assertTrue(converged, msg='The fit did not converge from a supplied starting point')
        self.assertTrue(np.allclose(prior.kappa_hat, self.prior.kappa_hat, atol=1E-2), msg='The starting point changed where the fit landed')

    def test_fit_with_only_an_intercept_matches_the_normal_prior(self):

        # A design matrix of ones makes the prior mean shared across markers, which is
        # exactly the model NormalPrior fits
        intercept = jnp.asarray(np.ones((self.m, 1)))

        linear, converged = self.fitted_prior(X=intercept)

        normal = NormalPrior(self.m, int_points=self.int_points, T=self.T)
        normal.fit(self.log_likelihood, max_epochs=1000, verbose=False)

        self.assertTrue(converged, msg='The intercept-only fit did not converge')
        self.assertAlmostEqual(float(linear.kappa_hat[0]), float(normal.mu_hat), places=6, msg='An intercept-only linear prior should reproduce the normal prior mean')
        self.assertAlmostEqual(float(linear.sigma_hat), float(normal.sigma_hat), places=6, msg='An intercept-only linear prior should reproduce the normal prior standard deviation')

    def test_fit_is_invariant_to_a_per_gene_offset(self):

        # Curves only have to be correct up to a per-gene additive constant, so shifting
        # each one by a different amount cannot move the fit
        offset_prior, converged = self.fitted_prior(log_f=self.log_likelihood_offset)

        self.assertTrue(converged, msg='The fit did not converge on offset curves')
        self.assertTrue(np.allclose(offset_prior.kappa_hat, self.prior.kappa_hat, atol=1E-8), msg='A per-gene offset moved the coefficients')
        self.assertAlmostEqual(float(offset_prior.sigma_hat), float(self.prior.sigma_hat), places=8, msg='A per-gene offset moved the standard deviation')

    def test_fit_is_reproducible(self):

        first, _ = self.fitted_prior()

        self.assertTrue(np.allclose(first.kappa_hat, self.prior.kappa_hat), msg='The fit is not reproducible from a seed')
        self.assertAlmostEqual(float(first.sigma_hat), float(self.prior.sigma_hat), places=12, msg='The fit is not reproducible from a seed')


class TestLinearPriorPosteriorInference(LinearPriorTestCase):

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

        prior = LinearPrior(self.m, int_points=self.int_points, T=self.T)

        self.assertIsNone(prior.posterior_info, msg='A prior should report no posterior frame until posterior inference')

    def test_posterior_inference_requires_a_fit(self):

        prior = LinearPrior(self.m, int_points=self.int_points, T=self.T)

        with self.assertRaises(RuntimeError, msg='Posterior inference before fitting should raise'):
            prior.posterior_inference(self.log_likelihood, self.X)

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

        self.assertTrue(np.allclose(post_means, mean, atol=1E-3), msg='The posterior means do not match the conjugate posterior')

        # The bounds are read off an empirical cumulative density on a bounded grid, so
        # they are only accurate to about the spacing of that grid
        self.assertTrue(np.allclose(ci_lb, mean - quantile * sd, atol=1E-2), msg='The lower bounds do not match the conjugate posterior')
        self.assertTrue(np.allclose(ci_ub, mean + quantile * sd, atol=1E-2), msg='The upper bounds do not match the conjugate posterior')

    def test_posterior_inference_shrinks_towards_the_predicted_mean(self):

        post_means, _, _, _, _ = self.summaries(self.prior)

        post_means = np.asarray(post_means)
        predicted = self.design @ np.asarray(self.prior.kappa_hat)

        # Each marker is shrunk towards its own predicted effect size, so the posterior
        # mean lies between the observation and that prediction rather than between the
        # observation and a single shared mean
        lower = np.minimum(self.beta_hat, predicted)
        upper = np.maximum(self.beta_hat, predicted)

        self.assertTrue(np.all(post_means >= lower - 1E-6), msg='Posterior means should not fall below the observation and the prediction')
        self.assertTrue(np.all(post_means <= upper + 1E-6), msg='Posterior means should not rise above the observation and the prediction')

    def test_posterior_inference_depends_on_the_covariates(self):

        post_means, _, _, _, _ = self.summaries(self.prior)

        shuffled = jnp.asarray(self.design[self.generator.permutation(self.m)])
        shuffled_means, _, _, _, _ = self.summaries(self.prior, X=shuffled)

        # The covariates enter the prior mean, so reassigning them to different markers
        # has to change the posterior. This is what separates this prior from a shared one
        self.assertGreater(float(np.abs(np.asarray(post_means) - np.asarray(shuffled_means)).max()), 1E-2, msg='The posterior does not depend on the design matrix')

        # And the shuffled design is still handled exactly
        mean, _ = self.conjugate_posterior(self.prior, X=shuffled)

        self.assertTrue(np.allclose(shuffled_means, mean, atol=1E-3), msg='The posterior means do not match the conjugate posterior for a permuted design')

    def test_posterior_inference_is_monotone_in_the_precision_weighted_mean(self):

        post_means, _, _, _, _ = self.summaries(self.prior)

        predicted = self.design @ np.asarray(self.prior.kappa_hat)
        sigma = float(self.prior.sigma_hat)

        # The observation and the prediction enter the posterior only through their
        # precision-weighted sum, so the posterior mean has to increase in it. Ordering by
        # the observation alone would not do, since a marker with a smaller observation can
        # still have the larger posterior mean once its covariates are taken into account
        weighted = self.beta_hat / self.se**2 + predicted / sigma**2
        order = np.argsort(weighted)

        self.assertTrue(np.all(np.diff(np.asarray(post_means)[order]) >= -1E-6), msg='The posterior mean is not increasing in the precision-weighted mean')

        # And the observation alone genuinely does not order the posterior, so the test
        # above is saying something the covariates are needed for
        by_observation = np.argsort(self.beta_hat)

        self.assertFalse(np.all(np.diff(np.asarray(post_means)[by_observation]) >= -1E-6), msg='The covariates should break the ordering by observation alone')

    def test_posterior_inference_credible_intervals(self):

        post_means, ci_lb, ci_ub, _, _ = self.summaries(self.prior)

        self.assertTrue(np.all(np.asarray(ci_lb) <= np.asarray(ci_ub)), msg='Credible interval lower bounds should be less than upper bounds')
        self.assertTrue(np.all(np.asarray(post_means) >= np.asarray(ci_lb)), msg='Posterior means should be greater than the lower bound')
        self.assertTrue(np.all(np.asarray(post_means) <= np.asarray(ci_ub)), msg='Posterior means should be smaller than the upper bound')

    def test_posterior_inference_credible_intervals_widen_with_coverage(self):

        _, narrow_lb, narrow_ub, _, _ = self.summaries(self.prior, ci_coverage=0.5)
        _, wide_lb, wide_ub, _, _ = self.summaries(self.prior, ci_coverage=0.99)

        self.assertTrue(np.all(np.asarray(wide_lb) < np.asarray(narrow_lb)), msg='Wider coverage should lower the lower bound')
        self.assertTrue(np.all(np.asarray(wide_ub) > np.asarray(narrow_ub)), msg='Wider coverage should raise the upper bound')

    def test_posterior_inference_credible_intervals_cover_the_truth(self):

        for coverage in [0.5, 0.95]:
            _, ci_lb, ci_ub, _, _ = self.summaries(self.prior, ci_coverage=coverage)

            covered = np.mean((self.beta >= np.asarray(ci_lb)) & (self.beta <= np.asarray(ci_ub)))

            # The intervals are calibrated when the prior is correct, which it is here up
            # to the estimation of its parameters
            self.assertAlmostEqual(float(covered), coverage, delta=0.03, msg='The credible intervals are not calibrated')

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

        # This prior has no atom at zero, so the two densities overlap only on the cell
        # that straddles it and the rate cannot exceed one half by more than its mass
        ci_grid_delta = 20 / 4000

        self.assertTrue(np.all(lfsr <= 0.5 + ci_grid_delta), msg='The local false sign rate should not exceed one half')

        magnitude = np.abs(np.asarray(post_means))
        far = magnitude > np.percentile(magnitude, 75)
        near = magnitude < np.percentile(magnitude, 25)

        self.assertLess(float(lfsr[far].mean()), float(lfsr[near].mean()), msg='Markers further from zero should be more certain of their sign')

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


class TestLinearPriorLatentScale(LinearPriorTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior, cls.converged = cls.fitted_prior(latent_omega=0.1)

    def test_fit(self):

        self.assertTrue(self.converged, msg='The fitting procedure did not converge on the latent scale')

        self.assertEqual(self.prior.kappa_hat.shape, (self.p,), msg='There should be one coefficient per column of the design matrix')
        self.assertTrue(np.all(np.isfinite(np.asarray(self.prior.kappa_hat))), msg='The coefficients are not finite')
        self.assertGreater(float(self.prior.sigma_hat), 0.0, msg='The estimated standard deviation should be positive')

        self.assertTrue(np.all(np.isfinite(np.asarray(self.prior.kappa_se))), msg='The coefficient standard errors are not finite')
        self.assertTrue(np.isfinite(self.prior.sigma_se), msg='The standard error of the standard deviation is not finite')

    def test_fit_keeps_the_sign_of_the_coefficients(self):

        # The transform is monotone and maps zero to zero, so a covariate that raises the
        # effect size on one scale raises it on the other
        self.assertTrue(np.all(np.sign(np.asarray(self.prior.kappa_hat)) == np.sign(self.kappa)), msg='The coefficients changed sign on the latent scale')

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

        # The prior is evaluated on the latent scale and corrected by the Jacobian of the
        # transform, so the posterior it implies is not the log-odds one
        self.assertGreater(float(np.abs(np.asarray(latent) - np.asarray(log_odds)).max()), 1E-2, msg='The latent scale should give a different posterior')


if __name__ == '__main__':

    unittest.main()
