import unittest

import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np

from rvlrs import SinhTrapezoidInfIntegrator
from rvlrs.inference import LinearGeneBayesPrior


class LinearGeneBayesPriorTestCase(unittest.TestCase):

    r'''A fixture whose slab mean depends on a covariate through a log link.

    A fraction $\pi_0$ of the effects are exactly zero. The rest are drawn from a gamma
    density whose mean magnitude is $\exp (\mathbf{x}_i^\top \bm{\upkappa})$ and whose
    dispersion $\phi$ is shared, with only a fifth of the mass on the positive side, and
    the observations are normal around them.

    The parameters are deliberately not fit to convergence. Each fold is stopped when its
    validation evidence stops improving, so the estimates are regularized rather than
    maximum likelihood, and they depend on where the optimizer started. The tests
    therefore check the structure of the cross validation, the direction and rough size of
    the covariate effect, and the agreement between folds, rather than exact recovery.

    The slab is kept well separated from the spike, with a mean magnitude several times the
    observation noise. A gamma slab can imitate the spike as its shape or scale approaches
    zero, and the fit is drawn to that boundary when the two are close.
    '''

    @classmethod
    def setUpClass(cls):

        cls.generator = np.random.default_rng(42)

        cls.int_points = 200
        # The gamma slab puts real mass past the reach of the default half-width, so
        # this fixture widens the grid rather than truncating the prior it is fitting
        cls.T = 5

        cls.m = 1500
        cls.folds = 5
        cls.n_val_sets = 1

        cls.kappa = np.array([np.log(3.0), 0.5])
        cls.phi = 0.5
        cls.pi_pos = 0.2
        cls.pi_0 = 0.5
        cls.se = 1.0

        cls.covariate = cls.generator.normal(0.0, 1.0, cls.m)
        cls.design = np.column_stack((np.ones(cls.m), cls.covariate))
        cls.p = cls.design.shape[1]
        cls.X = jnp.asarray(cls.design)

        slab_mean = np.exp(cls.design @ cls.kappa)
        magnitude = cls.generator.gamma(1 / cls.phi, cls.phi * slab_mean)

        spike = cls.generator.binomial(1, cls.pi_0, cls.m)
        positive = cls.generator.binomial(1, cls.pi_pos, cls.m)

        cls.beta = np.where(spike == 1, 0.0, np.where(positive == 1, magnitude, -magnitude))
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
    def new_prior(cls, latent_omega=None, seed=42):

        return LinearGeneBayesPrior(
            cls.m, cls.folds, cls.n_val_sets, latent_omega=latent_omega,
            seed=seed, int_points=cls.int_points, T=cls.T
        )

    @classmethod
    def fitted_prior(cls, log_f=None, latent_omega=None, max_epochs=300, **kwargs):

        prior = cls.new_prior(latent_omega=latent_omega)
        converged = prior.fit(
            log_f if log_f is not None else cls.log_likelihood, cls.X,
            lr=1E-2, max_epochs=max_epochs, patience=5, verbose=False, **kwargs
        )

        return prior, converged

    def summaries(self, prior, log_f=None, X=None, ci_coverage=0.95):

        prior.posterior_inference(
            log_f if log_f is not None else self.log_likelihood,
            self.X if X is None else X,
            ci_coverage=ci_coverage, ci_low=-30, ci_high=30, ci_points=6001
        )

        return prior.post_means, prior.ci_lb, prior.ci_ub, prior.lfdr, prior.lfsr


class TestLinearGeneBayesPriorInit(LinearGeneBayesPriorTestCase):

    def test_init(self):

        prior = self.new_prior()

        self.assertEqual(prior.m, self.m, msg='The number of markers was not retained')
        self.assertEqual(prior.folds, self.folds, msg='The number of folds was not retained')
        self.assertEqual(prior.n_val_sets, self.n_val_sets, msg='The number of validation sets was not retained')
        self.assertIsNone(prior.omega, msg='The prior should default to the log-odds scale')

        self.assertIsInstance(prior.integrator, SinhTrapezoidInfIntegrator)
        self.assertEqual(prior.integrator.N, self.int_points, msg='The integration points were not passed to the integrator')

        # Nothing is estimated on construction
        self.assertIsNone(prior.params_hats, msg='The parameters should not be set on construction')

    def test_init_passes_keywords_to_the_integrator(self):

        prior = LinearGeneBayesPrior(self.m, self.folds, self.n_val_sets, int_points=self.int_points, T=5)

        self.assertAlmostEqual(prior.integrator.T, 5, places=10, msg='The half-width was not passed to the integrator')

    def test_init_on_the_latent_scale(self):

        prior = self.new_prior(latent_omega=0.1)

        self.assertAlmostEqual(prior.omega, 0.1, places=10, msg='The prevalence was not retained')


class TestLinearGeneBayesPriorFolds(LinearGeneBayesPriorTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior = cls.new_prior()

    def test_sample_folds(self):

        sample_folds = np.asarray(self.prior.sample_folds)

        self.assertEqual(sample_folds.shape, (self.m,), msg='Every marker should be assigned to a fold')
        self.assertTrue(np.all((sample_folds >= 0) & (sample_folds < self.folds)), msg='A fold assignment is out of range')

        # The assignment is a permutation of a tiled range, so the folds are balanced to
        # within one marker
        counts = np.bincount(sample_folds, minlength=self.folds)

        self.assertEqual(counts.sum(), self.m, msg='The fold assignment does not cover every marker')
        self.assertLessEqual(int(counts.max() - counts.min()), 1, msg='The folds are not balanced')

    def test_fold_partition_shapes(self):

        n_train = self.folds - self.n_val_sets - 1

        self.assertEqual(self.prior.train_folds.shape, (self.folds, n_train), msg='The training folds have the wrong dimensions')
        self.assertEqual(self.prior.val_folds.shape, (self.folds, self.n_val_sets), msg='The validation folds have the wrong dimensions')
        self.assertEqual(self.prior.test_folds.shape, (self.folds, 1), msg='The test folds have the wrong dimensions')

    def test_fold_partition_is_a_partition(self):

        for fit in range(self.folds):

            train = set(np.asarray(self.prior.train_folds[fit]).tolist())
            validation = set(np.asarray(self.prior.val_folds[fit]).tolist())
            test = set(np.asarray(self.prior.test_folds[fit]).tolist())

            # No fold may be used for two purposes in the same fit, and together they have
            # to account for every fold
            self.assertEqual(len(train & validation), 0, msg='A fold is used for both training and validation')
            self.assertEqual(len(train & test), 0, msg='A fold is used for both training and testing')
            self.assertEqual(len(validation & test), 0, msg='A fold is used for both validation and testing')
            self.assertSetEqual(train | validation | test, set(range(self.folds)), msg='The folds of a fit do not partition every fold')

    def test_every_fold_is_held_out_exactly_once(self):

        test_folds = sorted(np.asarray(self.prior.test_folds).ravel().tolist())

        # This is what makes every marker's prior out of sample. If a fold were held out
        # twice, another would never be, and those markers would be shrunk by a model that
        # had already seen them
        self.assertListEqual(test_folds, list(range(self.folds)), msg='Each fold should be held out by exactly one fit')

    def test_fold_assignment_is_reproducible(self):

        first = np.asarray(self.new_prior(seed=7).sample_folds)
        second = np.asarray(self.new_prior(seed=7).sample_folds)

        self.assertTrue(np.array_equal(first, second), msg='The fold assignment is not reproducible from a seed')

    def test_fold_assignment_depends_on_the_seed(self):

        first = np.asarray(self.new_prior(seed=1).sample_folds)
        second = np.asarray(self.new_prior(seed=2).sample_folds)

        self.assertFalse(np.array_equal(first, second), msg='Different seeds should give different fold assignments')


class TestLinearGeneBayesPriorFit(LinearGeneBayesPriorTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior, cls.converged = cls.fitted_prior()

    def test_fit(self):

        self.assertTrue(self.converged, msg='Not every fold stopped early')

        # One set of parameters per fold, since each fold is fit on its own training data
        self.assertEqual(self.prior.kappa_hats.shape, (self.folds, self.p), msg='The coefficients have the wrong dimensions')
        self.assertEqual(self.prior.phi_hats.shape, (self.folds,), msg='The dispersions have the wrong dimensions')
        self.assertEqual(self.prior.pi_pos_hats.shape, (self.folds,), msg='The positive weights have the wrong dimensions')
        self.assertEqual(self.prior.pi_0_hats.shape, (self.folds,), msg='The spike weights have the wrong dimensions')

    def test_fit_parameters_are_valid(self):

        self.assertTrue(np.all(np.isfinite(np.asarray(self.prior.kappa_hats))), msg='A coefficient is not finite')
        self.assertTrue(np.all(np.asarray(self.prior.phi_hats) > 0), msg='A dispersion should be positive')

        for weights, name in [(self.prior.pi_pos_hats, 'positive'), (self.prior.pi_0_hats, 'spike')]:
            weights = np.asarray(weights)
            self.assertTrue(np.all(weights > 0), msg=f'A {name} weight should be positive')
            self.assertTrue(np.all(weights < 1), msg=f'A {name} weight should be below one')

    def test_fit_recovers_the_covariate_effect(self):

        slopes = np.asarray(self.prior.kappa_hats)[:, 1]

        # The slab mean is exponential in the linear predictor, so the slope is the log
        # change in mean effect size per unit of the covariate. Early stopping regularizes
        # the estimate, so it is the direction and rough size that are checked
        self.assertTrue(np.all(slopes > 0), msg='The covariate effect should be positive')
        self.assertAlmostEqual(float(slopes.mean()), self.kappa[1], delta=0.25, msg='The covariate effect is far from the truth')

    def test_fit_recovers_the_sign_weight(self):

        # Only a fifth of the continuous mass was drawn on the positive side
        weights = np.asarray(self.prior.pi_pos_hats)

        self.assertTrue(np.all(weights < 0.5), msg='The fit did not learn that most effects are negative')
        self.assertAlmostEqual(float(weights.mean()), self.pi_pos, delta=0.15, msg='The positive weight is far from the truth')

    def test_fit_folds_agree(self):

        kappa = np.asarray(self.prior.kappa_hats)

        # The folds share most of their training data, so their estimates should be close
        # to one another even though none of them is a maximum likelihood estimate
        spread = kappa.max(axis=0) - kappa.min(axis=0)

        self.assertTrue(np.all(spread < 0.5), msg='The folds disagree too much about the coefficients')
        self.assertLess(float(np.ptp(np.asarray(self.prior.pi_pos_hats))), 0.2, msg='The folds disagree too much about the sign weight')

    def test_fit_returns_diagnostics_when_asked(self):

        # The folds are fit independently and stop at different epochs, so the diagnostics
        # come back one record per fold rather than as a single stacked one
        batch_size = 100
        _, (converged, sgd_diagnostics) = self.fitted_prior(
            batch_size=batch_size, diagnostics=True
        )

        self.assertTrue(converged, msg='Not every fold stopped early')
        self.assertEqual(len(sgd_diagnostics), self.folds, msg='There should be one record per fold')

        for fold, fold_diagnostics in enumerate(sgd_diagnostics):

            iterations = len(fold_diagnostics.loss)

            self.assertGreater(iterations, 0, msg=f'Fold {fold} reported no iterations')

            for name, value in vars(fold_diagnostics).items():
                if value is None:
                    continue

                self.assertEqual(len(value), iterations, msg=f'{name} of fold {fold} does not have one entry per iteration')
                self.assertTrue(np.all(np.isfinite(np.asarray(value))), msg=f'{name} of fold {fold} is not finite')

            # This prior stops early on held-out markers rather than on a decrement
            self.assertIsNone(fold_diagnostics.decrement, msg='A fold stopped on validation loss should report no decrement')

            # The history is on the unconstrained scale, which is the coefficients followed
            # by the dispersion and the two weights
            self.assertEqual(fold_diagnostics.params.shape, (iterations, self.p + 3), msg=f'The parameter history of fold {fold} has the wrong width')
            self.assertTrue(np.allclose(np.linalg.norm(np.asarray(fold_diagnostics.params), axis=-1), np.asarray(fold_diagnostics.param_norm)), msg=f'The parameter norm of fold {fold} is not the norm of its history')

            self.assertAlmostEqual(float(fold_diagnostics.learning_rate[0]), 1E-2, places=10, msg=f'Fold {fold} did not start at the requested learning rate')
            self.assertLess(float(fold_diagnostics.learning_rate[-1]), 1E-2, msg=f'The learning rate of fold {fold} should decay')

    def test_fit_diagnostics_report_the_validation_loss_of_each_epoch(self):

        # Validation happens once per epoch, so an epoch's loss is repeated across the
        # iterations of that epoch. This prior holds markers back, so it has one to report
        batch_size = 100
        _, (_, sgd_diagnostics) = self.fitted_prior(batch_size=batch_size, diagnostics=True)

        fold_diagnostics = sgd_diagnostics[0]
        train_samples = int(np.sum(np.isin(np.asarray(self.prior.sample_folds), np.asarray(self.prior.train_folds[0]))))
        steps_per_epoch = (train_samples + batch_size - 1) // batch_size

        val_loss = np.asarray(fold_diagnostics.val_loss)

        self.assertEqual(len(val_loss) % steps_per_epoch, 0, msg='The diagnostics should cover whole epochs')

        by_epoch = val_loss.reshape(-1, steps_per_epoch)

        for epoch, epoch_val_loss in enumerate(by_epoch):
            self.assertEqual(len(np.unique(epoch_val_loss)), 1, msg=f'The validation loss of epoch {epoch} is not constant across its iterations')

        # Early stopping fires once the validation loss stops improving, so the epoch it
        # kept cannot be the last one it ran
        self.assertLess(float(by_epoch[:, 0].min()), float(by_epoch[-1, 0]), msg='The fit should have stopped after the validation loss stopped improving')

    def test_fit_reports_when_a_fold_runs_out_of_epochs(self):

        # Convergence here means every fold stopped early rather than exhausting its
        # epochs, so too few epochs has to be reported as a failure to converge
        prior, (converged, sgd_diagnostics) = self.fitted_prior(max_epochs=2, diagnostics=True)

        self.assertFalse(converged, msg='Two epochs should not be enough for early stopping')

        self.assertIsNone(prior.params_hats, msg='An unconverged fit should not store estimates')

        # A fold that ran out of epochs is the one worth inspecting, so its diagnostics
        # come back even though the estimates do not
        self.assertEqual(len(sgd_diagnostics), self.folds, msg='There should be one record per fold')

        for fold_diagnostics in sgd_diagnostics:
            self.assertGreater(len(fold_diagnostics.loss), 0, msg='An unconverged fold should still report its iterations')

    def test_fit_accepts_an_initial_guess(self):

        # Because the fit is stopped early rather than run to convergence, a different
        # starting point lands somewhere different. It still has to produce a usable fit
        prior, converged = self.fitted_prior(init_kappa=jnp.asarray(self.kappa))

        self.assertTrue(converged, msg='The fit did not converge from a supplied starting point')
        self.assertTrue(np.all(np.asarray(prior.kappa_hats)[:, 1] > 0), msg='The covariate effect should be positive from any starting point')

    def test_fit_is_invariant_to_a_per_gene_offset(self):

        # Curves only have to be correct up to a per-gene additive constant, so shifting
        # each one by a different amount cannot move the fit
        offset_prior, converged = self.fitted_prior(log_f=self.log_likelihood_offset)

        self.assertTrue(converged, msg='The fit did not converge on offset curves')
        self.assertTrue(np.allclose(offset_prior.kappa_hats, self.prior.kappa_hats, atol=1E-8), msg='A per-gene offset moved the coefficients')
        self.assertTrue(np.allclose(offset_prior.pi_0_hats, self.prior.pi_0_hats, atol=1E-8), msg='A per-gene offset moved the spike weights')

    def test_fit_is_reproducible(self):

        first, _ = self.fitted_prior()

        self.assertTrue(np.allclose(first.kappa_hats, self.prior.kappa_hats), msg='The fit is not reproducible from a seed')
        self.assertTrue(np.allclose(first.phi_hats, self.prior.phi_hats), msg='The fit is not reproducible from a seed')


class TestLinearGeneBayesPriorPosteriorInference(LinearGeneBayesPriorTestCase):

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

        prior = self.new_prior()

        self.assertIsNone(prior.posterior_info, msg='A prior should report no posterior frame until posterior inference')

    def test_posterior_inference_requires_a_fit(self):

        prior = self.new_prior()

        with self.assertRaises(RuntimeError, msg='Posterior inference before fitting should raise'):
            prior.posterior_inference(self.log_likelihood, self.X)

    def test_posterior_inference(self):

        summaries = self.summaries(self.prior)

        self.assertEqual(len(summaries), 5, msg='Posterior inference should store five summaries')

        for summary in summaries:
            self.assertEqual(summary.shape, (self.m,), msg='A posterior summary has the wrong dimensions')
            self.assertTrue(np.all(np.isfinite(np.asarray(summary))), msg='A posterior summary is not finite')

    def test_posterior_inference_uses_the_fold_that_never_trained_on_a_marker(self):

        post_means = np.asarray(self.summaries(self.prior)[0])

        fit = 2
        held_out = int(self.prior.test_folds[fit, 0])
        selected = np.asarray(self.prior.sample_folds) == held_out

        saved = self.prior.params_hats

        try:
            # Move only this fit's intercept. The markers it never trained on are exactly
            # the ones it is responsible for, so they are the only ones that may change
            self.prior.params_hats = saved.at[fit, 0].set(saved[fit, 0] + 2.0)
            perturbed = np.asarray(self.summaries(self.prior)[0])
        finally:
            self.prior.params_hats = saved

        changed = np.abs(perturbed - post_means) > 1E-6

        self.assertGreater(int(selected.sum()), 0, msg='The held out fold should contain markers')
        self.assertEqual(int((changed & ~selected).sum()), 0, msg='A marker was shrunk by a fold that trained on it')
        self.assertTrue(np.all(changed[selected]), msg='A held out marker was not shrunk by its own fold')

    def test_posterior_inference_follows_the_covariate(self):

        post_means = np.abs(np.asarray(self.summaries(self.prior)[0]))

        low = self.covariate < np.percentile(self.covariate, 25)
        high = self.covariate > np.percentile(self.covariate, 75)

        # The slab mean is exponential in the covariate, so markers with a high covariate
        # are shrunk towards a larger effect size than markers with a low one
        self.assertGreater(float(post_means[high].mean()), 2 * float(post_means[low].mean()), msg='The posterior does not follow the covariate')

    def test_posterior_inference_depends_on_the_design_matrix(self):

        post_means = np.asarray(self.summaries(self.prior)[0])

        shuffled = jnp.asarray(self.design[self.generator.permutation(self.m)])
        shuffled_means = np.asarray(self.summaries(self.prior, X=shuffled)[0])

        # The covariates enter the slab mean, so reassigning them to different markers has
        # to change the posterior
        self.assertGreater(float(np.abs(post_means - shuffled_means).max()), 1E-2, msg='The posterior does not depend on the design matrix')

    def test_posterior_inference_is_mostly_negative(self):

        post_means = np.asarray(self.summaries(self.prior)[0])

        # Most of the slab is on the negative side, so most posterior means are too
        self.assertGreater(float(np.mean(post_means < 0)), 0.5, msg='The posterior should follow the negative slab')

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

        post_means, _, _, spike, _ = self.summaries(self.prior)
        _, ci_lb, ci_ub, _, _ = self.summaries(self.prior, ci_coverage=0.5)

        outside = (np.asarray(post_means) > np.asarray(ci_ub)) | (np.asarray(post_means) < np.asarray(ci_lb))
        spike = np.asarray(spike)

        # When the requested coverage is not much larger than the spike, the interval
        # barely reaches past zero while the mean is still pulled away by the slab, so the
        # mean falls outside it. This is a property of the posterior rather than a defect,
        # and it is why the containment above is only checked at the default coverage.
        # Whether it happens depends on how far the slab pulls the mean as well as on the
        # size of the spike, so the two groups overlap rather than separating cleanly
        self.assertTrue(np.any(outside), msg='A narrow coverage should produce intervals that exclude the mean')
        self.assertGreater(float(spike[outside].min()), 0.35, msg='Only markers with a substantial spike should have the mean outside a narrow interval')
        self.assertGreater(float(spike[outside].mean()), 2 * float(spike[~outside].mean()), msg='Markers with the mean outside a narrow interval should carry more spike than the rest')

    def test_posterior_inference_local_false_discovery_rate(self):

        _, _, _, lfdr, lfsr = self.summaries(self.prior)

        lfdr = np.asarray(lfdr)

        # The rate is the mass at zero, which for this prior is the probability the marker
        # belongs to the spike. The spike sits inside the mass on either side of zero, so
        # it bounds the local false sign rate from below
        self.assertTrue(np.all(lfdr >= -1E-8), msg='The local false discovery rate should be non-negative')
        self.assertTrue(np.all(lfdr <= 1.0 + 1E-8), msg='The local false discovery rate should not exceed one')
        self.assertTrue(np.all(np.asarray(lfsr) >= lfdr - 1E-8), msg='The local false sign rate should include the spike')

        # A marker with a large observation is unlikely to belong to the spike
        magnitude = np.abs(self.beta_hat)
        far = magnitude > np.percentile(magnitude, 75)
        near = magnitude < np.percentile(magnitude, 25)

        self.assertLess(float(lfdr[far].mean()), float(lfdr[near].mean()), msg='Large observations should be less likely to belong to the spike')

    def test_posterior_inference_local_false_sign_rate(self):

        post_means, _, _, _, lfsr = self.summaries(self.prior)

        lfsr = np.asarray(lfsr)

        # The spike is shared by both densities, so unlike a prior without one this rate is
        # not bounded by one half
        self.assertTrue(np.all(lfsr >= -1E-8), msg='The local false sign rate should be non-negative')
        self.assertTrue(np.all(lfsr <= 1.0 + 1E-8), msg='The local false sign rate should not exceed one')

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

        unshifted = np.asarray(self.summaries(self.prior)[0])

        self.assertTrue(np.allclose(post_means, unshifted, atol=1E-8), msg='A per-gene offset moved the posterior means')


class TestLinearGeneBayesPriorLatentScale(LinearGeneBayesPriorTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior, cls.converged = cls.fitted_prior(latent_omega=0.1)

    def test_fit(self):

        self.assertTrue(self.converged, msg='Not every fold stopped early on the latent scale')

        self.assertEqual(self.prior.kappa_hats.shape, (self.folds, self.p), msg='The coefficients have the wrong dimensions')
        self.assertTrue(np.all(np.isfinite(np.asarray(self.prior.kappa_hats))), msg='A coefficient is not finite')
        self.assertTrue(np.all(np.asarray(self.prior.phi_hats) > 0), msg='A dispersion should be positive')

    def test_fit_keeps_the_covariate_effect(self):

        # The transform is monotone and maps zero to zero, so a covariate that raises the
        # effect size on one scale raises it on the other
        self.assertTrue(np.all(np.asarray(self.prior.kappa_hats)[:, 1] > 0), msg='The covariate effect should be positive on the latent scale')

    def test_posterior_inference(self):

        post_means, ci_lb, ci_ub, _, lfsr = self.summaries(self.prior)

        self.assertTrue(np.all(np.isfinite(np.asarray(post_means))), msg='The posterior means are not finite')
        self.assertTrue(np.all(np.asarray(ci_lb) <= np.asarray(ci_ub)), msg='Credible interval lower bounds should be less than upper bounds')
        self.assertTrue(np.all((np.asarray(lfsr) >= -1E-8) & (np.asarray(lfsr) <= 1.0 + 1E-8)), msg='The local false sign rate should be a probability')

        # Containment of the mean holds for all but a handful of markers, which sit far out
        # in the tail of the transformed grid
        outside = (np.asarray(post_means) > np.asarray(ci_ub)) | (np.asarray(post_means) < np.asarray(ci_lb))

        self.assertLessEqual(int(outside.sum()), 5, msg='Too many posterior means fall outside their credible interval')

    def test_differs_from_the_log_odds_scale(self):

        log_odds_prior, _ = self.fitted_prior()

        latent = np.asarray(self.summaries(self.prior)[0])
        log_odds = np.asarray(self.summaries(log_odds_prior)[0])

        # The slab is evaluated on the latent scale and corrected by the Jacobian of the
        # transform, so the posterior it implies is not the log-odds one
        self.assertGreater(float(np.abs(latent - log_odds).max()), 1E-2, msg='The latent scale should give a different posterior')


if __name__ == '__main__':

    unittest.main()
