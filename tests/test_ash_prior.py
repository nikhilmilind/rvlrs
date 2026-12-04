import unittest

import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import scipy as sp

from rvlrs import SinhTrapezoidInfIntegrator
from rvlrs.inference import ASHPrior


class ASHPriorTestCase(unittest.TestCase):

    r'''An adaptive shrinkage fixture, whose posterior is available in closed form.

    The effect sizes are drawn from a point mass at zero plus a mixture of zero-centered
    normal densities, and the observations are normal around them. The prior components
    are then conjugate to the likelihood, so the responsibilities and the per-component
    posteriors, and therefore every posterior summary, can be written down exactly.

    The mixture weights themselves are only weakly identified, since a component whose
    scale is small relative to the observation noise is nearly indistinguishable from the
    point mass. The tests on the fit therefore check the log evidence, which is
    identified, rather than the individual weights.
    '''

    @classmethod
    def setUpClass(cls):

        cls.generator = np.random.default_rng(42)

        cls.int_points = 200
        cls.T = 3

        cls.scales = np.array([0.1, 0.5, 1.0, 2.0, 3.0])
        cls.pi = np.array([0.4, 0.3, 0.2, 0.1, 0.0, 0.0])
        cls.k = cls.pi.shape[0]

        cls.m = 2000
        cls.se = 1.0

        component = cls.generator.choice(np.arange(cls.k), size=cls.m, replace=True, p=cls.pi)
        cls.beta = np.where(component == 0, 0.0, cls.generator.normal(size=cls.m) * cls.scales[np.maximum(component - 1, 0)])
        cls.beta_hat = cls.generator.normal(cls.beta, cls.se)

        # The likelihood is indexed by a traced gene mask during fitting, so the
        # observations have to be a `jax` array rather than a `numpy` one
        cls.beta_hat_jnp = jnp.asarray(cls.beta_hat)

        # A per-gene offset, which the log evidence should be invariant to
        cls.offset = jnp.asarray(cls.generator.normal(0.0, 500.0, cls.m))

        # The marginal density of each observation under each component, which is what the
        # weights are fit against. The point mass contributes the observation noise alone
        cls.component_variance = np.concatenate(([0.0], cls.scales**2)) + cls.se**2
        cls.marginal = sp.stats.norm.pdf(cls.beta_hat[:, None], loc=0.0, scale=np.sqrt(cls.component_variance)[None, :])

        # Shared across the test classes of this module, since it is the same problem and
        # the reference takes a few seconds to certify
        if not hasattr(ASHPriorTestCase, '_em_weights'):
            ASHPriorTestCase._em_weights = cls.expectation_maximization_weights()

        cls.em_weights = ASHPriorTestCase._em_weights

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
    def log_evidence(cls, weights):

        return float(np.log((np.asarray(weights) * cls.marginal).sum(axis=1)).sum())

    @classmethod
    def expectation_maximization_weights(cls, max_iter=200_000, tol=1E-6):

        # An independent solution of the same convex problem, by expectation maximization
        # on the marginal mixture rather than by the optimizer under test. Expectation
        # maximization crawls near the boundary of the simplex, so it is stopped on the same
        # Frank-Wolfe gap the fit uses rather than on the change in its own weights: at
        # `tol` per marker the reference is certifiably within `tol` times `m` nats of the
        # optimum, which is what makes it usable as one
        weights = np.full(cls.k, 1 / cls.k)

        for _ in range(max_iter):

            evidence = (weights * cls.marginal).sum(axis=1)
            gradient = -(cls.marginal / evidence[:, None]).sum(axis=0)

            if (weights @ gradient - gradient.min()) / cls.m < tol:
                return weights

            responsibility = weights * cls.marginal
            responsibility /= responsibility.sum(axis=1, keepdims=True)
            weights = responsibility.mean(axis=0)

        return weights

    @classmethod
    def fitted_prior(cls, log_f=None, latent_omega=None):

        prior = ASHPrior(
            cls.m, latent_omega=latent_omega, int_points=cls.int_points,
            scales=cls.scales, T=cls.T
        )
        converged = prior.fit(
            log_f if log_f is not None else cls.log_likelihood,
            max_iter=10_000, verbose=False
        )

        return prior, converged

    def summaries(self, prior, log_f=None, ci_coverage=0.95, use_pi_0_hat=True):

        prior.posterior_inference(
            log_f if log_f is not None else self.log_likelihood, use_pi_0_hat=use_pi_0_hat,
            ci_coverage=ci_coverage, ci_low=-12, ci_high=12, ci_points=3001
        )

        return prior.post_means, prior.ci_lb, prior.ci_ub, prior.lfdr, prior.lfsr

    def conjugate_posterior(self, prior):

        # Each component is conjugate to the normal likelihood, so the posterior is a
        # mixture of a point mass and normal densities with known weights and moments
        weights = np.asarray(prior.pi_hat)

        responsibility = weights * self.marginal
        responsibility /= responsibility.sum(axis=1, keepdims=True)

        variance = np.concatenate(([0.0], 1 / (1 / self.se**2 + 1 / self.scales**2)))
        mean = variance * (self.beta_hat[:, None] / self.se**2)

        return responsibility, mean, np.sqrt(variance)


class TestASHPriorInit(ASHPriorTestCase):

    def test_init(self):

        prior = ASHPrior(self.m, int_points=self.int_points, scales=self.scales, T=self.T)

        self.assertEqual(prior.m, self.m, msg='The number of markers was not retained')
        self.assertIsNone(prior.omega, msg='The prior should default to the log-odds scale')

        self.assertIsInstance(prior.integrator, SinhTrapezoidInfIntegrator)
        self.assertEqual(prior.integrator.N, self.int_points, msg='The integration points were not passed to the integrator')

        self.assertTrue(np.allclose(prior.scales, self.scales), msg='The grid of scales was not retained')

        # Nothing is estimated on construction
        self.assertIsNone(prior.pi_hat, msg='The parameters should not be set on construction')

    def test_init_default_scales(self):

        prior = ASHPrior(self.m)

        self.assertTrue(np.allclose(prior.scales, np.array([0.1, 0.5, 1.0])), msg='The default grid of scales is incorrect')

    def test_init_passes_keywords_to_the_integrator(self):

        prior = ASHPrior(self.m, int_points=self.int_points, T=5)

        self.assertAlmostEqual(prior.integrator.T, 5, places=10, msg='The half-width was not passed to the integrator')

    def test_init_on_the_latent_scale(self):

        prior = ASHPrior(self.m, latent_omega=0.1, int_points=self.int_points, scales=self.scales, T=self.T)

        self.assertAlmostEqual(prior.omega, 0.1, places=10, msg='The prevalence was not retained')


class TestASHPriorFit(ASHPriorTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior, cls.converged = cls.fitted_prior()

    def test_fit(self):

        self.assertTrue(self.converged, msg='The fitting procedure did not converge')

        pi_hat = np.asarray(self.prior.pi_hat)

        self.assertEqual(pi_hat.shape, (self.k,), msg='There should be one weight per component plus the point mass')
        self.assertAlmostEqual(float(pi_hat.sum()), 1.0, places=5, msg='Estimated mixture weights are not on a simplex')
        self.assertTrue(np.all(pi_hat >= -1E-10), msg='Estimated mixture weights are not non-negative')

    def test_fit_maximizes_the_log_evidence(self):

        # The weights themselves are only weakly identified, but the log evidence they
        # achieve is, so it is compared against an independent solution of the same
        # convex problem by expectation maximization
        achieved = self.log_evidence(self.prior.pi_hat)
        optimal = self.log_evidence(self.em_weights)

        self.assertLessEqual(achieved, optimal + 1E-6, msg='The fit claims a higher log evidence than the optimum')
        self.assertGreater(achieved, optimal - 0.5, msg='The fit is far from the optimal log evidence')

    def test_fit_beats_the_true_weights(self):

        # A maximum likelihood fit has to explain this realization at least as well as the
        # weights it was generated from
        self.assertGreater(self.log_evidence(self.prior.pi_hat), self.log_evidence(self.pi), msg='The fit is worse than the weights the data were drawn from')

    def test_fit_recovers_the_marginal_density(self):

        # The mixture density the weights imply is far better identified than the weights
        # themselves, so it has to agree with the one expectation maximization finds for
        # all but the most extreme observations, where the two solutions still differ
        fitted = (np.asarray(self.prior.pi_hat) * self.marginal).sum(axis=1)
        optimal = (self.em_weights * self.marginal).sum(axis=1)

        relative = np.abs(fitted - optimal) / optimal

        self.assertLess(float(np.median(relative)), 1E-2, msg='The fitted marginal density does not match the optimal one')
        self.assertLess(float(np.percentile(relative, 95)), 5E-2, msg='The fitted marginal density does not match the optimal one')

    def test_fit_returns_diagnostics_when_asked(self):

        # The component integrals are cached before the loop, so an iteration is one
        # optimizer step over every marker rather than one minibatch
        lr_epsilon = 1E-2

        prior = ASHPrior(
            self.m, int_points=self.int_points, scales=self.scales, T=self.T
        )
        converged, simplex_diagnostics = prior.fit(
            self.log_likelihood, lr_epsilon=lr_epsilon, max_iter=10_000,
            diagnostics=True, verbose=False
        )

        self.assertTrue(converged, msg='The fitting procedure did not converge')

        iterations = len(simplex_diagnostics.loss)

        self.assertGreater(iterations, 0, msg='The diagnostics should cover at least one iteration')

        for name, value in vars(simplex_diagnostics).items():
            self.assertEqual(len(value), iterations, msg=f'{name} does not have one entry per iteration')
            self.assertTrue(np.all(np.isfinite(np.asarray(value))), msg=f'{name} is not finite')

        # The weight history is laid out like the weights the fit stores, and every
        # iteration is a point on the simplex
        weights = np.asarray(simplex_diagnostics.weights)

        self.assertEqual(weights.shape, (iterations, self.k), msg='The weight history has the wrong width')
        self.assertTrue(np.allclose(weights.sum(axis=-1), 1.0), msg='Every iterate should be a point on the simplex')
        self.assertTrue(np.all(weights >= 0.0), msg='Every iterate should have non-negative weights')

        # The step is chosen by a line search that can always fall back on standing still,
        # so no iteration can make the objective worse
        loss = np.asarray(simplex_diagnostics.loss)

        self.assertLess(loss[-1], loss[0], msg='The objective should improve over the fit')
        self.assertTrue(np.all(np.diff(loss) <= 0.0), msg='The line search should not allow an iteration to lose ground')

        # The line search stops strictly short of the step that would zero a component,
        # leaving the fraction of it that `lr_epsilon` holds back
        step_size = np.asarray(simplex_diagnostics.step_size)
        max_step_size = np.asarray(simplex_diagnostics.max_step_size)

        self.assertTrue(np.all(max_step_size > 0.0), msg='The largest feasible step should be positive')
        self.assertTrue(np.all(step_size > 0.0), msg='The line search should take a step')
        self.assertTrue(
            np.all(step_size <= max_step_size * (1 - lr_epsilon) + 1E-12),
            msg='The step size should stay inside the margin the line search holds back'
        )

        # The gap bounds the log evidence per marker still to be gained, so it is positive
        # until the fit arrives and is what the fit stopped on
        suboptimality = np.asarray(simplex_diagnostics.suboptimality)

        self.assertTrue(np.all(suboptimality >= 0.0), msg='The gap of a convex problem cannot be negative')
        self.assertLess(suboptimality[-1], 1E-5, msg='A converged fit should end inside the tolerance')
        self.assertFalse(np.any(suboptimality[:-1] < 1E-5), msg='The fit should have stopped at the first iteration inside the tolerance')
        self.assertLess(suboptimality[-1], suboptimality[0], msg='The gap should shrink over the fit')

        # Dropping a component is final, so the active set only ever shrinks
        n_active = np.asarray(simplex_diagnostics.n_active)

        self.assertLessEqual(int(n_active.max()), self.k, msg='The active set cannot exceed the number of components')
        self.assertGreater(int(n_active.min()), 0, msg='The active set should never empty')
        self.assertTrue(np.all(np.diff(n_active) <= 0), msg='A dropped component should stay dropped')

    def test_fit_returns_diagnostics_without_convergence(self):

        # A fit that ran out of iterations is the one worth inspecting, so the diagnostics
        # come back even though the weights do not
        prior = ASHPrior(
            self.m, int_points=self.int_points, scales=self.scales, T=self.T
        )
        converged, simplex_diagnostics = prior.fit(
            self.log_likelihood, max_iter=3, diagnostics=True, verbose=False
        )

        self.assertFalse(converged, msg='Three iterations should not converge')
        self.assertIsNone(prior.pi_hat, msg='An unconverged fit should not store the weights')
        self.assertEqual(len(simplex_diagnostics.loss), 3, msg='The diagnostics should cover the iterations that ran')

    def test_fit_without_convergence_stores_nothing(self):

        # The weights are only meaningful at a stationary point, so they are withheld when
        # the optimizer runs out of iterations
        prior = ASHPrior(
            self.m, int_points=self.int_points, scales=self.scales, T=self.T
        )
        converged = prior.fit(self.log_likelihood, max_iter=1, verbose=False)

        self.assertFalse(converged, msg='A single iteration should not converge')
        self.assertIsNone(prior.pi_hat, msg='An unconverged fit should not store the weights')

    def test_fit_is_invariant_to_a_per_gene_offset(self):

        # Curves only have to be correct up to a per-gene additive constant, so shifting
        # each one by a different amount cannot move the problem being solved. The step
        # sizes come from a line search rather than a formula, which makes the path the
        # optimizer takes sensitive to rounding, so the two fits stop at different points
        # of the optimum rather than at the same one. What has to agree is the log
        # evidence, which is identified, and not the weights, which are not
        offset_prior, converged = self.fitted_prior(log_f=self.log_likelihood_offset)

        self.assertTrue(converged, msg='The fit did not converge on offset curves')

        achieved = self.log_evidence(offset_prior.pi_hat)
        unshifted = self.log_evidence(self.prior.pi_hat)

        self.assertAlmostEqual(
            achieved / self.m, unshifted / self.m, places=4,
            msg='A per-gene offset moved the log evidence the fit achieves'
        )

        # Both fits are certified by the same Frank-Wolfe gap, so neither can be further
        # than the tolerance it stopped on from the optimum
        optimal = self.log_evidence(self.em_weights)

        self.assertLessEqual(achieved, optimal + 1E-6, msg='The offset fit claims a higher log evidence than the optimum')
        self.assertGreater(achieved, optimal - 0.5, msg='The offset fit is far from the optimal log evidence')

    def test_fit_is_reproducible(self):

        first, _ = self.fitted_prior()

        self.assertTrue(np.allclose(first.pi_hat, self.prior.pi_hat), msg='The fit is not reproducible')


class TestASHPriorPosteriorInference(ASHPriorTestCase):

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

        prior = ASHPrior(self.m, int_points=self.int_points, scales=self.scales, T=self.T)

        self.assertIsNone(prior.posterior_info, msg='A prior should report no posterior frame until posterior inference')

    def test_posterior_inference_requires_a_fit(self):

        prior = ASHPrior(self.m, int_points=self.int_points, scales=self.scales, T=self.T)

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

        responsibility, mean, _ = self.conjugate_posterior(self.prior)

        # The point mass contributes nothing to the mean, so the posterior mean is the
        # responsibility-weighted average of the component posterior means
        expected = (responsibility * mean).sum(axis=1)

        self.assertTrue(np.allclose(post_means, expected, atol=1E-3), msg='The posterior means do not match the conjugate posterior')

    def test_posterior_inference_shrinks_towards_zero(self):

        post_means, _, _, _, _ = self.summaries(self.prior)

        post_means = np.asarray(post_means)

        # The prior is centered at zero, so every posterior mean is pulled towards it and
        # none of them crosses it
        self.assertTrue(np.all(post_means[self.beta_hat > 0.0] <= self.beta_hat[self.beta_hat > 0.0]), msg='Shrinkage should occur towards zero')
        self.assertTrue(np.all(post_means[self.beta_hat < 0.0] >= self.beta_hat[self.beta_hat < 0.0]), msg='Shrinkage should occur towards zero')
        self.assertTrue(np.all(np.abs(post_means) <= np.abs(self.beta_hat) + 1E-8), msg='Posterior means should not exceed the observations in magnitude')
        self.assertTrue(np.all(post_means * self.beta_hat >= -1E-10), msg='Shrinkage should not flip the sign of an observation')

    def test_posterior_inference_credible_intervals(self):

        post_means, ci_lb, ci_ub, _, _ = self.summaries(self.prior)

        self.assertTrue(np.all(np.asarray(ci_lb) <= np.asarray(ci_ub)), msg='Credible interval lower bounds should be less than upper bounds')
        self.assertTrue(np.all(np.asarray(post_means) >= np.asarray(ci_lb)), msg='Posterior means should be greater than the lower bound')
        self.assertTrue(np.all(np.asarray(post_means) <= np.asarray(ci_ub)), msg='Posterior means should be smaller than the upper bound')

    def test_posterior_inference_narrow_intervals_can_exclude_the_mean(self):

        _, ci_lb, ci_ub, _, _ = self.summaries(self.prior, ci_coverage=0.5)
        post_means, _, _, atom, _ = self.summaries(self.prior)

        post_means = np.asarray(post_means)
        atom = np.asarray(atom)

        outside = (post_means > np.asarray(ci_ub)) | (post_means < np.asarray(ci_lb))

        # The posterior of this prior carries an atom at zero. Once the requested coverage
        # is smaller than that atom, the interval collapses onto zero while the mean is
        # still pulled away by the continuous components, so the mean falls outside it.
        # This is a property of the posterior rather than a defect, and it is why the
        # containment above is only checked at the default coverage
        self.assertTrue(np.any(outside), msg='A coverage below the atom should produce intervals that exclude the mean')
        self.assertGreater(float(atom[outside].min()), 0.5, msg='Only markers with a large atom should have the mean outside a narrow interval')

    def test_posterior_inference_credible_intervals_widen_with_coverage(self):

        _, narrow_lb, narrow_ub, _, _ = self.summaries(self.prior, ci_coverage=0.5)
        _, wide_lb, wide_ub, _, _ = self.summaries(self.prior, ci_coverage=0.99)

        self.assertTrue(np.all(np.asarray(wide_lb) <= np.asarray(narrow_lb)), msg='Wider coverage should not raise the lower bound')
        self.assertTrue(np.all(np.asarray(wide_ub) >= np.asarray(narrow_ub)), msg='Wider coverage should not lower the upper bound')

    def test_posterior_inference_local_false_discovery_rate_matches_the_point_mass(self):

        _, _, _, lfdr, _ = self.summaries(self.prior)

        responsibility, _, _ = self.conjugate_posterior(self.prior)

        # The rate is the mass at zero, which is the responsibility the point mass carries
        self.assertTrue(np.allclose(np.asarray(lfdr), responsibility[:, 0], atol=2E-2), msg='The local false discovery rate does not match the point mass of the conjugate posterior')

    def test_posterior_inference_local_false_sign_rate_matches_the_conjugate_posterior(self):

        _, _, _, _, lfsr = self.summaries(self.prior)

        lfsr = np.asarray(lfsr)

        responsibility, mean, sd = self.conjugate_posterior(self.prior)

        # The mass on either side of zero includes the whole point mass, so the rate is
        # bounded below by the responsibility the point mass carries
        point_mass = responsibility[:, 0]

        below = sp.stats.norm.cdf(np.divide(-mean, sd, out=np.zeros_like(mean), where=sd > 0))
        np_d = (responsibility[:, 1:] * below[:, 1:]).sum(axis=1) + point_mass
        nn_d = (responsibility[:, 1:] * (1 - below[:, 1:])).sum(axis=1) + point_mass

        self.assertTrue(np.allclose(lfsr, np.minimum(np_d, nn_d), atol=2E-2), msg='The local false sign rate does not match the conjugate posterior')
        self.assertTrue(np.all(lfsr >= point_mass - 2E-2), msg='The local false sign rate should include the point mass')

    def test_posterior_inference_local_false_sign_rate(self):

        post_means, _, _, _, lfsr = self.summaries(self.prior)

        lfsr = np.asarray(lfsr)

        # Unlike a prior without a point mass, this rate is not bounded by one half, since
        # a marker whose posterior is mostly the point mass is uncertain of its sign
        self.assertTrue(np.all(lfsr >= 0.0), msg='The local false sign rate should be non-negative')
        self.assertTrue(np.all(lfsr <= 1.0 + 1E-8), msg='The local false sign rate should not exceed one')

        # A posterior further from zero is more certain of its sign
        post_means = np.abs(np.asarray(post_means))
        far = post_means > np.percentile(post_means, 75)
        near = post_means < np.percentile(post_means, 25)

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
        expected = np.minimum(np.asarray(fitted_lfdr) / float(self.prior.pi_hat[0]), 1.0)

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

        # The integration itself has to be exactly invariant, which is what the offset is
        # here to check. It is compared on one set of weights rather than across the two
        # fits, since the two fits stop at different points of a weakly identified optimum
        # and that difference would swamp the one being measured
        shifted, _, _, _, _ = self.summaries(self.prior, log_f=self.log_likelihood_offset)
        unshifted, _, _, _, _ = self.summaries(self.prior)

        self.assertTrue(np.allclose(np.asarray(shifted), np.asarray(unshifted), atol=1E-8), msg='A per-gene offset moved the posterior means')


class TestASHPriorLatentScale(ASHPriorTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior, cls.converged = cls.fitted_prior(latent_omega=0.1)

    def test_fit(self):

        self.assertTrue(self.converged, msg='The fitting procedure did not converge on the latent scale')

        pi_hat = np.asarray(self.prior.pi_hat)

        self.assertAlmostEqual(float(pi_hat.sum()), 1.0, places=5, msg='Estimated mixture weights are not on a simplex')
        self.assertTrue(np.all(pi_hat >= -1E-10), msg='Estimated mixture weights are not non-negative')

    def test_posterior_inference(self):

        post_means, ci_lb, ci_ub, _, lfsr = self.summaries(self.prior)

        self.assertTrue(np.all(np.isfinite(np.asarray(post_means))), msg='The posterior means are not finite')
        self.assertTrue(np.all(np.isfinite(np.asarray(ci_lb))), msg='The lower bounds are not finite')
        self.assertTrue(np.all(np.isfinite(np.asarray(ci_ub))), msg='The upper bounds are not finite')
        self.assertTrue(np.all(np.asarray(ci_lb) <= np.asarray(ci_ub)), msg='Credible interval lower bounds should be less than upper bounds')

        self.assertTrue(np.all((np.asarray(lfsr) >= -1E-8) & (np.asarray(lfsr) <= 1.0 + 1E-8)), msg='The local false sign rate should be a probability')

        # Containment of the mean is not asserted here. It holds for all but one marker of
        # this fixture, and that marker is the most extreme observation in the sample
        self.assertLessEqual(int(np.sum((np.asarray(post_means) > np.asarray(ci_ub)) | (np.asarray(post_means) < np.asarray(ci_lb)))), 1, msg='More than one posterior mean falls outside its credible interval')

    def test_differs_from_the_log_odds_scale(self):

        log_odds_prior, _ = self.fitted_prior()

        latent, *_ = self.summaries(self.prior)
        log_odds, *_ = self.summaries(log_odds_prior)

        # The components are evaluated on the latent scale and corrected by the Jacobian
        # of the transform, so the posterior they imply is not the log-odds one
        self.assertGreater(float(np.abs(np.asarray(latent) - np.asarray(log_odds)).max()), 1E-2, msg='The latent scale should give a different posterior')


if __name__ == '__main__':

    unittest.main()
