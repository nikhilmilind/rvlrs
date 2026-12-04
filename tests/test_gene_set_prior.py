import contextlib
import io
import unittest
import warnings

import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import scipy as sp

from rvlrs import SinhTrapezoidInfIntegrator
from rvlrs.inference import GeneSetPrior, NormalPrior


class GeneSetPriorTestCase(unittest.TestCase):

    r'''A fixture whose gene sets partition the genes, which makes every set an independent sample.

    Each gene draws an effect size from a normal whose mean and standard deviation both
    depend on its set. The three sets differ in both quantities, so a fit that varied only
    the mean or only the width could not recover them. One set is centred on zero with a
    width of its own, which separates a shift from a spread.

    A partition is the case worth having a fixture for. Marginally the observations in set
    $j$ are drawn from $\mathcal{N} (\kappa_j, \tau_j^2 + s^2)$, so the maximum likelihood
    estimates of the set follow from its own observations alone. The reference is obtained
    by maximizing the exact marginal of each set numerically with `scipy`, on the same
    parameterization the prior optimizes, which is an independent path to the same
    estimand rather than a restatement of the fit.

    The observation standard deviation is well below the widths of the sets, so the widths
    are identified by the data rather than confounded with the noise. The sets have to be
    disjoint, so every fixture here is a partition, and the rejection of an overlap is
    covered by `TestGeneSetPriorValidateIndicators`.
    '''

    @classmethod
    def setUpClass(cls):

        cls.generator = np.random.default_rng(42)

        cls.int_points = 200
        cls.T = 3

        cls.m = 2400
        cls.kappa = np.array([-0.5, 0.6, 0.0])
        cls.tau = np.array([0.4, 0.9, 0.6])
        cls.se = 0.3

        cls.init_tau = 0.5

        # Each gene belongs to exactly one of the three sets, so the indicator matrix has
        # a single one in every row
        cls.group = np.repeat(np.arange(3), cls.m // 3)

        cls.design = np.zeros((cls.m, 3))
        cls.design[np.arange(cls.m), cls.group] = 1.0

        cls.p = cls.design.shape[1]
        cls.X = jnp.asarray(cls.design)

        cls.beta = cls.generator.normal(cls.design @ cls.kappa, cls.design @ cls.tau)

        cls.beta_hat = cls.generator.normal(cls.beta, cls.se)

        # The likelihood is indexed by a traced gene mask during fitting, so the
        # observations have to be a `jax` array rather than a `numpy` one
        cls.beta_hat_jnp = jnp.asarray(cls.beta_hat)

        # A per-gene offset, which the log evidence should be invariant to
        cls.offset = jnp.asarray(cls.generator.normal(0.0, 500.0, cls.m))

        (
            cls.kappa_mle, cls.tau_mle,
            cls.kappa_se_reference, cls.tau_se_reference,
            cls.blocks_reference
        ) = cls.partition_reference()

    @classmethod
    def marginal_reference(cls, observations, init_kappa=None):

        r'''Maximizes the exact marginal of one group of observations.

        The optimization is over $(\kappa, \log \tau)$, which is the parameterization
        `GeneSetPrior` optimizes, so the estimates and the inverse observed information
        are directly comparable to what a fit reports.

        Args:
            observations (numpy.ndarray): The observed effect sizes of one group.
            init_kappa (float): The starting mean, which defaults to the sample mean.

        Returns:
            theta (numpy.ndarray): The maximizer, of length two.
            inv_information (numpy.ndarray): The inverse observed information at it, of
                shape `(2, 2)`.
        '''

        def negative_log_likelihood(theta):

            kappa, tau = theta[0], np.exp(theta[1])

            density = sp.stats.norm.pdf(
                observations, kappa, np.sqrt(tau**2 + cls.se**2)
            )

            return -np.log(density).sum()

        start = np.array([
            observations.mean() if init_kappa is None else init_kappa,
            np.log(cls.init_tau)
        ])

        result = sp.optimize.minimize(negative_log_likelihood, start, method='L-BFGS-B')

        # The observed information of the exact marginal by central differences, which is
        # accurate enough to compare standard errors to a few percent
        hessian = sp.optimize.approx_fprime(
            result.x,
            lambda theta: sp.optimize.approx_fprime(theta, negative_log_likelihood, 1E-5),
            1E-5
        )

        return result.x, np.linalg.inv((hessian + hessian.T) / 2)

    @classmethod
    def partition_reference(cls):

        # Every set is an independent sample from its own normal marginal, so its
        # estimates and their standard errors follow from its own observations alone
        kappa = np.zeros(cls.p)
        tau = np.zeros(cls.p)

        kappa_se = np.zeros(cls.p)
        tau_se = np.zeros(cls.p)

        blocks = np.zeros((cls.p, 2, 2))

        for index in range(cls.p):

            theta, inv_information = cls.marginal_reference(cls.beta_hat[cls.group == index])

            kappa[index] = theta[0]
            tau[index] = np.exp(theta[1])

            blocks[index] = inv_information

            # The width is mapped back from its log by the delta method
            kappa_se[index] = np.sqrt(inv_information[0, 0])
            tau_se[index] = np.sqrt(np.exp(2 * theta[1]) * inv_information[1, 1])

        return kappa, tau, kappa_se, tau_se, blocks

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
    def fitted_prior(
        cls, log_f=None, X=None, latent_omega=None, max_epochs=2000,
        init_tau=None, tau_floor=None, floor_scale=3.0, **kwargs
    ):

        r'''Fits a prior to the fixture, with the boundary warnings suppressed.

        A fit that rests a contribution on the floor warns, and a fixture built in
        `setUpClass` would print that warning rather than assert on it. The tests that
        care about the warning call `fit` themselves inside `assertWarns`.
        '''

        prior = GeneSetPrior(
            cls.m, latent_omega=latent_omega, int_points=cls.int_points, T=cls.T,
            tau_floor=tau_floor, floor_scale=floor_scale
        )

        with warnings.catch_warnings():

            warnings.simplefilter('ignore', RuntimeWarning)

            converged = prior.fit(
                log_f if log_f is not None else cls.log_likelihood,
                cls.X if X is None else X,
                max_epochs=max_epochs,
                init_tau=cls.init_tau if init_tau is None else init_tau,
                verbose=False, **kwargs
            )

        return prior, converged

    @classmethod
    def fit_verbosely(cls, prior, log_f=None, X=None, max_epochs=2000, init_tau=None, **kwargs):

        r'''Fits with `verbose` set, discarding the progress bar but keeping the warnings.

        The boundary warnings are raised only when `verbose` is set, and the same flag
        turns on the progress bar, which is written to standard error. The bar is
        discarded here so that the suite stays silent while the warnings still reach
        `assertWarns`.
        '''

        with contextlib.redirect_stderr(io.StringIO()):

            return prior.fit(
                log_f if log_f is not None else cls.log_likelihood,
                cls.X if X is None else X,
                max_epochs=max_epochs,
                init_tau=cls.init_tau if init_tau is None else init_tau,
                verbose=True, **kwargs
            )

    def summaries(self, prior, log_f=None, X=None, ci_coverage=0.95):

        prior.posterior_inference(
            log_f if log_f is not None else self.log_likelihood,
            self.X if X is None else X,
            ci_coverage=ci_coverage, ci_low=-10, ci_high=10, ci_points=4001
        )

        return prior.post_means, prior.ci_lb, prior.ci_ub, prior.lfsr

    def exact_posterior(self, prior, X=None, ci_coverage=0.95):

        r'''The posterior of the fitted prior, in closed form.

        A normal prior against a normal likelihood is conjugate, so the posterior of a
        gene is itself normal. Every summary the prior reports is then available exactly,
        which is what the numerical integration is checked against.

        Args:
            prior (GeneSetPrior): A converged prior, whose estimates are read.
            X (jax.numpy.array): The indicator matrix, which defaults to the fixture's.
            ci_coverage (float): The coverage of the credible interval.

        Returns:
            post_means (numpy.ndarray): The posterior mean of every gene.
            ci_lb (numpy.ndarray): The lower bound of every credible interval.
            ci_ub (numpy.ndarray): The upper bound of every credible interval.
            lfsr (numpy.ndarray): The local false sign rate of every gene.
        '''

        design = self.design if X is None else np.asarray(X)

        kappa = design @ np.asarray(prior.kappa_hat)
        tau = design @ np.asarray(prior.tau_hat)

        # The posterior of a normal against a normal
        variance = 1 / (1 / self.se**2 + 1 / tau**2)
        mean = variance * (self.beta_hat / self.se**2 + kappa / tau**2)
        sd = np.sqrt(variance)

        post_means = mean

        below = sp.stats.norm.cdf(-mean / sd)
        lfsr = np.minimum(below, 1 - below)

        lower = (1 - ci_coverage) / 2

        return (
            post_means,
            sp.stats.norm.ppf(lower, mean, sd),
            sp.stats.norm.ppf(1 - lower, mean, sd),
            lfsr
        )

    def lrt_reference(self, prior, observations=None):

        r'''The likelihood ratio statistic of every set, in closed form.

        A normal prior against a normal likelihood integrates to a normal marginal, so the
        integral the fit evaluates numerically is a density that can be written down. The
        null puts every member of a set at an effect size of zero, which is the noise
        distribution alone, and a set whose width is pinned has a prior that is a point
        mass at its fitted mean, so its marginal is the noise distribution shifted there.

        Args:
            prior (GeneSetPrior): A converged prior, whose estimates are read.
            observations (numpy.ndarray): The observed effect sizes, which default to the
                fixture's.

        Returns:
            statistic (numpy.ndarray): The statistic of every set.
        '''

        observations = self.beta_hat if observations is None else observations

        kappa = np.asarray(prior.kappa_hat)
        tau = np.asarray(prior.tau_hat)
        floored = np.asarray(prior.tau_floored)

        statistic = np.zeros(self.p)

        for index in range(self.p):

            members = observations[self.group == index]

            # A pinned width leaves the prior of the set a point mass at its mean, so the
            # marginal loses the width and keeps only the noise
            scale = self.se if floored[index] else np.sqrt(tau[index]**2 + self.se**2)

            alternative = sp.stats.norm.logpdf(members, kappa[index], scale).sum()
            null = sp.stats.norm.logpdf(members, 0.0, self.se).sum()

            statistic[index] = 2 * (alternative - null)

        return statistic

    def mixture_log_p(self, statistic):

        r'''The log p-value of a statistic under the equal mixture of the two chi-squared tails.

        Built with `scipy` rather than with the survival functions the property uses, and
        combined on the log scale, since a statistic of any size sends both tails below
        what double precision can hold as a probability.

        Args:
            statistic (numpy.ndarray): The likelihood ratio statistic of every set.

        Returns:
            log_p (numpy.ndarray): The log p-value of every set.
        '''

        statistic = np.asarray(statistic)

        return np.logaddexp(
            np.log(0.5) + sp.stats.chi2.logsf(statistic, df=1),
            np.log(0.5) + sp.stats.chi2.logsf(statistic, df=2)
        )



class TestGeneSetPriorInit(GeneSetPriorTestCase):

    def test_init(self):

        prior = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)

        self.assertEqual(prior.m, self.m, msg='The number of genes was not retained')
        self.assertIsNone(prior.omega, msg='The prior should default to the log-odds scale')

        self.assertIsInstance(prior.integrator, SinhTrapezoidInfIntegrator)
        self.assertEqual(prior.integrator.N, self.int_points, msg='The integration points were not passed to the integrator')

        # Nothing is estimated on construction
        self.assertIsNone(prior.theta_hat, msg='The parameters should not be set on construction')

    def test_init_passes_keywords_to_the_integrator(self):

        prior = GeneSetPrior(self.m, int_points=self.int_points, T=5)

        self.assertAlmostEqual(prior.integrator.T, 5, places=10, msg='The half-width was not passed to the integrator')

    def test_init_on_the_latent_scale(self):

        prior = GeneSetPrior(self.m, latent_omega=0.1, int_points=self.int_points, T=self.T)

        self.assertAlmostEqual(prior.omega, 0.1, places=10, msg='The prevalence was not retained')

    def test_init_derives_the_floor_from_the_quadrature(self):

        # The grid is the hyperbolic sine of equally spaced points, and near the origin the
        # spacing in the effect size is the spacing in the transformed variable, which is
        # 2T over N minus one. A prior narrower than that falls between the nodes, so the
        # floor is a multiple of it rather than a fixed number
        prior = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)

        spacing = (2 * self.T) / (self.int_points - 1)

        self.assertAlmostEqual(prior.integrator.delta_x, spacing, places=12, msg='The integrator does not space its grid as the floor assumes')
        self.assertAlmostEqual(prior.tau_floor, 3.0 * spacing, places=12, msg='The floor should default to three grid cells')

    def test_init_scales_the_derived_floor(self):

        prior = GeneSetPrior(self.m, int_points=self.int_points, T=self.T, floor_scale=5.0)

        self.assertAlmostEqual(
            prior.tau_floor, 5.0 * (2 * self.T) / (self.int_points - 1), places=12,
            msg='The number of grid cells was not applied to the derived floor'
        )

    def test_init_derived_floor_falls_with_resolution(self):

        # Raising the number of integration points resolves a narrower prior, so the floor
        # it implies has to come down rather than stay put
        coarse = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)
        fine = GeneSetPrior(self.m, int_points=4 * self.int_points, T=self.T)

        self.assertLess(fine.tau_floor, coarse.tau_floor, msg='A finer grid should lower the floor')

    def test_init_retains_an_explicit_floor(self):

        prior = GeneSetPrior(self.m, int_points=self.int_points, T=self.T, tau_floor=0.2)

        self.assertAlmostEqual(prior.tau_floor, 0.2, places=12, msg='An explicit floor was not retained')

    def test_init_explicit_floor_ignores_the_scale(self):

        prior = GeneSetPrior(
            self.m, int_points=self.int_points, T=self.T, tau_floor=0.2, floor_scale=99.0
        )

        self.assertAlmostEqual(prior.tau_floor, 0.2, places=12, msg='An explicit floor should ignore the number of grid cells')

    def test_init_reports_no_floored_sets(self):

        prior = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)

        self.assertIsNone(prior.tau_floored, msg='No set should be reported as floored before a fit')


class TestGeneSetPriorValidateIndicators(GeneSetPriorTestCase):

    r'''The check that the design matrix really is a gene set indicator matrix.

    The prior mean and the prior standard deviation of a gene are both read off the one
    set it belongs to, and the per-set contributions to the standard deviation are
    positive by construction. That only has a reading while the entries are memberships
    and the sets partition the genes, so a matrix that is not a partition into disjoint
    indicator columns is rejected rather than fit.
    '''

    def indicators(self):

        return jnp.asarray(np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [1.0, 0.0]
        ]))

    def prior(self):

        return GeneSetPrior(4, int_points=self.int_points, T=self.T)

    def test_an_indicator_matrix_is_accepted(self):

        # No return value, so the assertion is that nothing is raised
        self.assertIsNone(self.prior().validate_indicators(self.indicators()), msg='A valid indicator matrix should be accepted')

    def test_a_partition_is_accepted(self):

        self.assertIsNone(self.prior().validate_indicators(jnp.eye(4)), msg='A partition into one set per gene should be accepted')

    def test_a_single_column_of_ones_is_accepted(self):

        self.assertIsNone(self.prior().validate_indicators(jnp.ones((4, 1))), msg='A shared baseline should be accepted')

    def test_a_one_dimensional_matrix_is_rejected(self):

        with self.assertRaises(ValueError, msg='A one-dimensional matrix should raise') as raised:
            self.prior().validate_indicators(jnp.ones(4))

        self.assertIn('two-dimensional', str(raised.exception), msg='The error should name the problem')

    def test_the_wrong_number_of_rows_is_rejected(self):

        # The rows are the genes, in the same order as the likelihoods, so a mismatch
        # would silently misalign every prior
        with self.assertRaises(ValueError, msg='A row count that is not m should raise') as raised:
            self.prior().validate_indicators(jnp.ones((5, 2)))

        self.assertIn('one row per curve', str(raised.exception), msg='The error should name the problem')

    def test_no_gene_sets_is_rejected(self):

        with self.assertRaises(ValueError, msg='A matrix with no columns should raise') as raised:
            self.prior().validate_indicators(jnp.ones((4, 0)))

        self.assertIn('at least one gene set', str(raised.exception), msg='The error should name the problem')

    def test_overlapping_sets_are_rejected(self):

        # The contributions are per-set priors rather than terms that accumulate, so a
        # gene in two sets has two priors and no way to choose between them
        overlapping = self.indicators().at[1, 0].set(1.0)

        with self.assertRaises(ValueError, msg='A gene in more than one set should raise') as raised:
            self.prior().validate_indicators(overlapping)

        self.assertIn('disjoint', str(raised.exception), msg='The error should name the problem')

    def test_continuous_entries_are_rejected(self):

        # A continuous covariate is what LinearPrior takes, and it has no reading as a
        # membership here
        continuous = self.indicators().at[0, 1].set(0.3)

        with self.assertRaises(ValueError, msg='An entry that is not a membership should raise') as raised:
            self.prior().validate_indicators(continuous)

        self.assertIn('zero or one', str(raised.exception), msg='The error should name the problem')

    def test_negative_entries_are_rejected(self):

        # A negative entry is the case the floor on the contributions does not cover,
        # since it could drive the prior standard deviation of a gene to zero or below
        negative = self.indicators().at[0, 1].set(-1.0)

        with self.assertRaises(ValueError, msg='A negative entry should raise') as raised:
            self.prior().validate_indicators(negative)

        self.assertIn('zero or one', str(raised.exception), msg='The error should name the problem')

    def test_a_gene_in_no_set_is_rejected(self):

        # A gene with an empty row has a prior standard deviation of zero, which is not a
        # prior at all
        empty = self.indicators().at[0, 0].set(0.0)

        with self.assertRaises(ValueError, msg='A gene in no set should raise') as raised:
            self.prior().validate_indicators(empty)

        self.assertIn('at least one gene set', str(raised.exception), msg='The error should name the problem')
        self.assertIn('1 of 4', str(raised.exception), msg='The error should count the genes it found')

    def test_fit_validates_the_indicator_matrix(self):

        # The check is reached before any fitting happens, so an invalid matrix costs
        # nothing rather than descending into NaN
        prior = GeneSetPrior(
            self.m, int_points=self.int_points, T=self.T
        )

        with self.assertRaises(ValueError, msg='Fitting on a continuous design matrix should raise') as raised:
            prior.fit(
                self.log_likelihood,
                jnp.asarray(self.generator.normal(0.0, 1.0, (self.m, 2))),
                max_epochs=1, init_tau=self.init_tau, verbose=False
            )

        # The starting width is checked first, so the matrix has to be the thing rejected
        # rather than the fit failing earlier for an unrelated reason
        self.assertIn('indicator matrix', str(raised.exception), msg='The matrix should be what is rejected')

        self.assertIsNone(prior.theta_hat, msg='A rejected fit should not store estimates')

    def test_fit_rejects_a_starting_width_at_the_floor(self):

        # The optimizer has to start inside the feasible region, since a start on the
        # boundary is already pinned and could never be shown to be free
        prior = GeneSetPrior(self.m, int_points=self.int_points, T=self.T, tau_floor=0.2)

        with self.assertRaises(ValueError, msg='A starting width at the floor should raise') as raised:
            prior.fit(self.log_likelihood, self.X, max_epochs=1, init_tau=0.2, verbose=False)

        self.assertIn('0.2', str(raised.exception), msg='The error should report the floor it compared against')

    def test_fit_rejects_a_starting_width_below_the_floor(self):

        prior = GeneSetPrior(self.m, int_points=self.int_points, T=self.T, tau_floor=0.2)

        with self.assertRaises(ValueError, msg='A starting width below the floor should raise'):
            prior.fit(self.log_likelihood, self.X, max_epochs=1, init_tau=0.1, verbose=False)

        self.assertIsNone(prior.theta_hat, msg='A rejected fit should not store estimates')

    def test_fit_rejects_a_non_positive_starting_width(self):

        # Zero and below are excluded by the same check, since the floor is positive
        prior = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)

        for init_tau in (0.0, -0.1):

            with self.assertRaises(ValueError, msg='A non-positive starting width should raise'):
                prior.fit(self.log_likelihood, self.X, max_epochs=1, init_tau=init_tau, verbose=False)

        self.assertIsNone(prior.theta_hat, msg='A rejected fit should not store estimates')


class TestGeneSetPriorFit(GeneSetPriorTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior, cls.converged = cls.fitted_prior()

    def test_fit(self):

        self.assertTrue(self.converged, msg='The fitting procedure did not converge')

        self.assertEqual(self.prior.kappa_hat.shape, (self.p,), msg='There should be one mean contribution per gene set')
        self.assertEqual(self.prior.tau_hat.shape, (self.p,), msg='There should be one standard deviation contribution per gene set')

        self.assertTrue(np.all(np.isfinite(np.asarray(self.prior.kappa_hat))), msg='The mean contributions are not finite')
        self.assertTrue(np.all(np.asarray(self.prior.tau_hat) >= self.prior.tau_floor), msg='Every standard deviation contribution should be at least the floor')

    def test_fit_leaves_the_floor_slack(self):

        # The widths of these sets sit far above the floor the quadrature implies, so every
        # estimate here is set by the data and every standard error is two-sided. This is
        # what makes the rest of this fixture's assertions about a free optimum
        self.assertEqual(self.prior.tau_floored.shape, (self.p,), msg='There should be one floor flag per gene set')
        self.assertFalse(bool(np.any(np.asarray(self.prior.tau_floored))), msg='No contribution should rest on the floor for a fixture with signal')

        self.assertTrue(
            np.all(np.asarray(self.prior.tau_hat) > 4 * self.prior.tau_floor),
            msg='The floor should be slack rather than merely satisfied'
        )

    def test_fit_information_is_finite_when_nothing_is_floored(self):

        # Nothing is pinned here, so the whole inverse observed information is inverted
        # and none of it is masked out
        self.assertTrue(np.all(np.isfinite(np.asarray(self.prior.inv_obs_info))), msg='The inverse observed information should be finite with no floored sets')
        self.assertTrue(np.all(np.isfinite(np.asarray(self.prior.tau_se))), msg='The standard deviation standard errors should be finite with no floored sets')
        self.assertTrue(np.all(np.isfinite(np.asarray(self.prior.squared_effect_se))), msg='The squared effect standard errors should be finite with no floored sets')

    def test_fit_holds_two_parameters_per_set(self):

        # The mean and the width are fit for every set, and nothing else
        self.assertEqual(self.prior.theta_hat.shape, (2 * self.p,), msg='There should be two parameters per gene set')

    def test_fit_recovers_the_partition_estimates(self):

        # The residual here is the convergence tolerance of the optimizer rather than
        # sampling noise, since both quantities describe the same realization
        self.assertTrue(np.allclose(self.prior.kappa_hat, self.kappa_mle, atol=1E-2), msg='The mean contributions are not the per-set maximum likelihood estimates')
        self.assertTrue(np.allclose(self.prior.tau_hat, self.tau_mle, atol=1E-2), msg='The standard deviation contributions are not the per-set maximum likelihood estimates')

    def test_fit_is_close_to_the_truth(self):

        # The estimates are compared to the truth in units of their own standard errors
        for index in range(self.p):

            self.assertLess(
                abs(float(self.prior.kappa_hat[index]) - self.kappa[index]),
                4 * float(self.prior.kappa_se[index]),
                msg='An estimated mean contribution is not close enough'
            )
            self.assertLess(
                abs(float(self.prior.tau_hat[index]) - self.tau[index]),
                4 * float(self.prior.tau_se[index]),
                msg='An estimated standard deviation contribution is not close enough'
            )

    def test_fit_separates_the_sets(self):

        # The sets differ in their standard deviation as well as their mean, and a fit
        # that only varied the mean would return the same width for all three
        tau_hat = np.asarray(self.prior.tau_hat)

        self.assertListEqual(
            list(np.argsort(tau_hat)), list(np.argsort(self.tau)),
            msg='The fit does not order the sets by their true standard deviation'
        )
        self.assertGreater(float(tau_hat.max() - tau_hat.min()), 0.3, msg='The fit should distinguish the widths of the sets')

    def test_fit_standard_errors_match_the_partition(self):

        # The observed information of the marginal model factorizes over the sets when they
        # partition the genes, so the standard errors follow from each set on its own
        self.assertEqual(self.prior.kappa_se.shape, (self.p,), msg='There should be one standard error per mean contribution')
        self.assertEqual(self.prior.tau_se.shape, (self.p,), msg='There should be one standard error per standard deviation contribution')

        self.assertTrue(np.allclose(self.prior.kappa_se, self.kappa_se_reference, rtol=5E-2), msg='The mean standard errors do not match the reference')
        self.assertTrue(np.allclose(self.prior.tau_se, self.tau_se_reference, rtol=5E-2), msg='The standard deviation standard errors do not match the reference')

        self.assertTrue(np.all(np.asarray(self.prior.tau_se) > 0.0), msg='The standard errors of the standard deviations should be positive')

    def test_fit_standard_deviation_standard_errors_use_the_log_scale(self):

        # The optimizer holds the log of the width, so the derivative that maps its
        # variance back is the width itself
        theta_hat = np.asarray(self.prior.theta_hat)
        inv_obs_info = np.asarray(self.prior.inv_obs_info)

        tau_hat = np.asarray(self.prior.tau_hat)
        reference = np.sqrt(tau_hat**2 * np.diag(inv_obs_info)[self.p:])

        self.assertTrue(np.allclose(self.prior.tau_se, reference, rtol=1E-6), msg='The standard deviation standard errors do not use the width')
        self.assertTrue(np.allclose(tau_hat, np.exp(theta_hat[self.p:]), rtol=1E-6), msg='The stored parameters are not the log of the width')

    def test_fit_mean_effects(self):

        # Without a point mass at zero the whole prior of a set is its slab, so the first
        # uncentered moment of its contribution is just its mean
        self.assertEqual(self.prior.mean_effect.shape, (self.p,), msg='There should be one mean effect per gene set')

        self.assertTrue(
            np.allclose(self.prior.mean_effect, np.asarray(self.prior.kappa_hat)),
            msg='The mean effects are not the mean contributions'
        )

    def test_fit_mean_effects_keep_the_sign(self):

        # Unlike the squared effect, the mean effect is signed, so it separates a set that
        # raises the effect sizes of its members from one that lowers them
        signed = np.flatnonzero(self.kappa)

        self.assertTrue(
            np.all(
                np.sign(np.asarray(self.prior.mean_effect))[signed] == np.sign(self.kappa)[signed]
            ),
            msg='A mean effect does not carry the sign of its set'
        )

    def test_fit_mean_effects_match_the_partition(self):

        # Each set is an independent sample, so its mean effect can be built from its own
        # maximum likelihood estimates
        self.assertTrue(np.allclose(self.prior.mean_effect, self.kappa_mle, atol=2E-2), msg='The mean effects do not match the reference')

    def test_fit_mean_effects_order_the_sets(self):

        # A set scores highly by shifting its members away from zero, and the set centred
        # on zero should fall between the other two
        truth = self.kappa

        self.assertListEqual(
            list(np.argsort(np.asarray(self.prior.mean_effect))), list(np.argsort(truth)),
            msg='The fit does not order the sets by their true mean effect'
        )

    def test_fit_mean_effects_are_close_to_the_truth(self):

        # The estimates are compared to the truth in units of their own standard errors
        truth = self.kappa

        for index in range(self.p):

            self.assertLess(
                abs(float(self.prior.mean_effect[index]) - truth[index]),
                4 * float(self.prior.mean_effect_se[index]),
                msg='An estimated mean effect is not close enough'
            )

    def test_fit_mean_effect_standard_errors_match_the_partition(self):

        # The delta method is applied to the reference estimates using the inverse observed
        # information of each set on its own, which is the block the fit should reproduce
        self.assertEqual(self.prior.mean_effect_se.shape, (self.p,), msg='There should be one standard error per mean effect')

        reference = np.sqrt(self.blocks_reference[:, 0, 0])

        self.assertTrue(np.allclose(self.prior.mean_effect_se, reference, rtol=5E-2), msg='The mean effect standard errors do not match the reference')

        self.assertTrue(np.all(np.asarray(self.prior.mean_effect_se) > 0.0), msg='The standard errors of the mean effects should be positive')

    def test_fit_mean_effect_standard_errors_are_the_mean_standard_errors(self):

        # The mean effect is the mean itself, so no transformation intervenes and there is
        # nothing for the delta method to do
        self.assertTrue(np.allclose(self.prior.mean_effect_se, self.prior.kappa_se, rtol=1E-10), msg='The mean effect standard errors are not the mean standard errors')

    def test_fit_mean_effect_standard_errors_ignore_the_width(self):

        # The width of the prior carries no gradient, so its block cannot enter
        widened = self.prior.inv_obs_info.at[self.p:, self.p:].multiply(10.0)

        perturbed = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)
        perturbed.theta_hat = self.prior.theta_hat
        perturbed.inv_obs_info = widened

        self.assertTrue(np.allclose(perturbed.mean_effect_se, self.prior.mean_effect_se, rtol=1E-10), msg='The width of the prior should not enter the mean effect standard errors')

    def test_fit_squared_effects(self):

        # The squared effect of a set is the second uncentered moment of its contribution,
        # which is the sum of the two squares
        self.assertEqual(self.prior.squared_effect.shape, (self.p,), msg='There should be one squared effect per gene set')

        self.assertTrue(np.all(np.asarray(self.prior.squared_effect) > 0.0), msg='Every squared effect should be positive')
        self.assertTrue(
            np.allclose(
                self.prior.squared_effect,
                np.asarray(self.prior.kappa_hat)**2 + np.asarray(self.prior.tau_hat)**2
            ),
            msg='The squared effects are not the squared mean and standard deviation'
        )

    def test_fit_squared_effects_match_the_partition(self):

        # Each set is an independent sample, so its squared effect can be built from its
        # own maximum likelihood estimates
        reference = self.kappa_mle**2 + self.tau_mle**2

        self.assertTrue(np.allclose(self.prior.squared_effect, reference, atol=2E-2), msg='The squared effects do not match the reference')

    def test_fit_squared_effects_order_the_sets(self):

        # A set scores highly by shifting its members or by widening their prior, so the
        # set centred on zero is ranked by its width alone
        truth = self.kappa**2 + self.tau**2

        self.assertListEqual(
            list(np.argsort(np.asarray(self.prior.squared_effect))), list(np.argsort(truth)),
            msg='The fit does not order the sets by their true squared effect'
        )

    def test_fit_squared_effect_standard_errors_match_the_partition(self):

        # The delta method is applied to the reference estimates using the inverse observed
        # information of each set on its own, which is the block the fit should reproduce
        self.assertEqual(self.prior.squared_effect_se.shape, (self.p,), msg='There should be one standard error per squared effect')

        reference = np.zeros(self.p)

        for index in range(self.p):

            kappa = self.kappa_mle[index]
            tau = self.tau_mle[index]

            gradient = np.array([
                2 * kappa,
                2 * tau**2
            ])

            reference[index] = np.sqrt(
                gradient @ self.blocks_reference[index] @ gradient
            )

        self.assertTrue(np.allclose(self.prior.squared_effect_se, reference, rtol=5E-2), msg='The squared effect standard errors do not match the reference')

        self.assertTrue(np.all(np.asarray(self.prior.squared_effect_se) > 0.0), msg='The standard errors of the squared effects should be positive')

    def test_fit_squared_effect_standard_errors_use_the_delta_method(self):

        # The gradient is taken with respect to the mean and the log of the width, and
        # only the block of the inverse observed information for one set enters
        inv_obs_info = np.asarray(self.prior.inv_obs_info)

        kappa_hat = np.asarray(self.prior.kappa_hat)
        tau_hat = np.asarray(self.prior.tau_hat)

        reference = np.zeros(self.p)

        for index in range(self.p):

            entries = [index, self.p + index]
            block = inv_obs_info[np.ix_(entries, entries)]

            gradient = np.array([
                2 * kappa_hat[index],
                2 * tau_hat[index]**2
            ])

            reference[index] = np.sqrt(gradient @ block @ gradient)

        self.assertTrue(np.allclose(self.prior.squared_effect_se, reference, rtol=1E-5), msg='The squared effect standard errors are not the delta method applied blockwise')

    def test_fit_squared_effect_confidence_intervals(self):

        ci_lb, ci_ub = self.prior.squared_effect_ci()

        self.assertEqual(ci_lb.shape, (self.p,), msg='There should be one lower bound per gene set')
        self.assertEqual(ci_ub.shape, (self.p,), msg='There should be one upper bound per gene set')

        ci_lb, ci_ub = np.asarray(ci_lb), np.asarray(ci_ub)

        self.assertTrue(np.all(np.isfinite(ci_lb)) and np.all(np.isfinite(ci_ub)), msg='The bounds should be finite when no set rests on the floor')
        self.assertTrue(np.all(ci_lb < ci_ub), msg='Lower bounds should be below upper bounds')

        squared_effect = np.asarray(self.prior.squared_effect)

        self.assertTrue(np.all(ci_lb < squared_effect), msg='The squared effects should be above their lower bounds')
        self.assertTrue(np.all(squared_effect < ci_ub), msg='The squared effects should be below their upper bounds')

    def test_fit_squared_effect_confidence_intervals_are_positive(self):

        # The interval is built on the log and mapped back, so it cannot reach below zero
        # the way a symmetric interval around a non-negative quantity can
        ci_lb, _ = self.prior.squared_effect_ci()

        self.assertTrue(np.all(np.asarray(ci_lb) > 0.0), msg='Every lower bound should be positive')

    def test_fit_squared_effect_confidence_intervals_are_geometric_about_the_estimate(self):

        # Exponentiating a symmetric interval leaves the estimate at the geometric rather
        # than the arithmetic midpoint of the bounds, which is what says the interval was
        # built on the log scale and not merely clipped at zero
        ci_lb, ci_ub = self.prior.squared_effect_ci()

        squared_effect = np.asarray(self.prior.squared_effect)

        self.assertTrue(
            np.allclose(np.sqrt(np.asarray(ci_lb) * np.asarray(ci_ub)), squared_effect, rtol=1E-6),
            msg='The squared effect should be the geometric midpoint of its bounds'
        )

        # And so the interval is asymmetric about the estimate, reaching further up
        self.assertTrue(
            np.all((np.asarray(ci_ub) - squared_effect) > (squared_effect - np.asarray(ci_lb))),
            msg='A log scale interval should reach further above the estimate than below'
        )

    def test_fit_squared_effect_confidence_intervals_use_the_delta_method(self):

        # The gradient of the log is that of the squared effect over the squared effect,
        # so the standard error on the log scale is the one squared_effect_se reports
        # divided by the estimate. The critical value comes from `scipy` rather than from the
        # implementation, so this is an independent path to the same bounds
        ci_lb, ci_ub = self.prior.squared_effect_ci()

        squared_effect = np.asarray(self.prior.squared_effect)
        log_se = np.asarray(self.prior.squared_effect_se) / squared_effect

        z_crit = sp.stats.norm.ppf(0.975)

        self.assertTrue(np.allclose(ci_lb, squared_effect * np.exp(-z_crit * log_se), rtol=1E-6), msg='The lower bounds do not match the delta method on the log scale')
        self.assertTrue(np.allclose(ci_ub, squared_effect * np.exp(z_crit * log_se), rtol=1E-6), msg='The upper bounds do not match the delta method on the log scale')

    def test_fit_squared_effect_confidence_intervals_nearly_match_the_symmetric_ones(self):

        # The standard errors here are a few percent of the estimates, and over that range
        # the exponential is close to linear, so the log interval and the symmetric one
        # built from squared_effect_se agree to well within their own width. This ties the
        # two summaries to the same underlying standard error
        ci_lb, ci_ub = self.prior.squared_effect_ci()

        squared_effect = np.asarray(self.prior.squared_effect)
        squared_effect_se = np.asarray(self.prior.squared_effect_se)

        self.assertTrue(np.all(squared_effect_se / squared_effect < 0.1), msg='This fixture should be in the regime where the two intervals nearly agree')

        z_crit = sp.stats.norm.ppf(0.975)

        self.assertTrue(np.allclose(ci_lb, squared_effect - z_crit * squared_effect_se, atol=1E-2), msg='The lower bounds should nearly match the symmetric interval')
        self.assertTrue(np.allclose(ci_ub, squared_effect + z_crit * squared_effect_se, atol=1E-2), msg='The upper bounds should nearly match the symmetric interval')

    def test_fit_squared_effect_confidence_intervals_widen_with_coverage(self):

        narrow_lb, narrow_ub = self.prior.squared_effect_ci(ci_coverage=0.5)
        wide_lb, wide_ub = self.prior.squared_effect_ci(ci_coverage=0.99)

        self.assertTrue(np.all(np.asarray(wide_lb) < np.asarray(narrow_lb)), msg='Wider coverage should lower the lower bound')
        self.assertTrue(np.all(np.asarray(wide_ub) > np.asarray(narrow_ub)), msg='Wider coverage should raise the upper bound')

    def test_fit_squared_effect_confidence_intervals_default_to_95_percent(self):

        default_lb, default_ub = self.prior.squared_effect_ci()
        explicit_lb, explicit_ub = self.prior.squared_effect_ci(ci_coverage=0.95)

        self.assertTrue(np.allclose(default_lb, explicit_lb), msg='The default coverage should be 0.95')
        self.assertTrue(np.allclose(default_ub, explicit_ub), msg='The default coverage should be 0.95')

    def test_fit_squared_effect_confidence_intervals_cover_the_truth(self):

        ci_lb, ci_ub = self.prior.squared_effect_ci()

        truth = self.kappa**2 + self.tau**2

        self.assertTrue(
            np.all((np.asarray(ci_lb) <= truth) & (truth <= np.asarray(ci_ub))),
            msg='The intervals should cover the true squared effect of every set'
        )

    def test_fit_returns_diagnostics_when_asked(self):

        # The diagnostics are per iteration, which is one minibatch, so an epoch
        # contributes one entry per batch rather than a single entry
        batch_size = 400
        steps_per_epoch = (self.m + batch_size - 1) // batch_size

        prior = GeneSetPrior(
            self.m, int_points=self.int_points, T=self.T
        )
        converged, sgd_diagnostics = prior.fit(
            self.log_likelihood, self.X, batch_size=batch_size, max_epochs=2000,
            init_tau=self.init_tau, diagnostics=True, verbose=False
        )

        self.assertTrue(converged, msg='The fitting procedure did not converge')

        iterations = len(sgd_diagnostics.loss)

        self.assertEqual(iterations % steps_per_epoch, 0, msg='The diagnostics should cover whole epochs')

        # This prior holds no genes back, so it has no validation loss to report
        self.assertIsNone(sgd_diagnostics.val_loss, msg='A fit with no held-out genes should report no validation loss')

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

        # The history is on the unconstrained scale the optimizer works with, which holds
        # the mean contributions, then the log of the widths
        self.assertEqual(sgd_diagnostics.params.shape, (iterations, 2 * self.p), msg='The parameter history should hold two parameters per gene set')
        self.assertTrue(np.allclose(np.linalg.norm(np.asarray(sgd_diagnostics.params), axis=-1), np.asarray(sgd_diagnostics.param_norm)), msg='The parameter norm should be the norm of the parameter history')

        self.assertAlmostEqual(float(sgd_diagnostics.learning_rate[0]), 1E-2, places=10, msg='The first iteration should use the requested learning rate')
        self.assertLess(float(sgd_diagnostics.learning_rate[-1]), 1E-2, msg='The learning rate should decay')
        self.assertTrue(np.all(np.asarray(sgd_diagnostics.step_norm) > 0.0), msg='Every iteration should move the parameters')

    def test_fit_returns_diagnostics_without_convergence(self):

        # A fit that ran out of epochs is the one worth inspecting, so the diagnostics come
        # back even though the estimates do not
        prior = GeneSetPrior(
            self.m, int_points=self.int_points, T=self.T
        )
        converged, sgd_diagnostics = prior.fit(
            self.log_likelihood, self.X, batch_size=self.m, max_epochs=3,
            init_tau=self.init_tau, diagnostics=True, verbose=False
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
        self.assertIsNone(prior.kappa_hat, msg='An unconverged fit should not report mean contributions')
        self.assertIsNone(prior.tau_hat, msg='An unconverged fit should not report standard deviation contributions')
        self.assertIsNone(prior.mean_effect, msg='An unconverged fit should not report mean effects')
        self.assertIsNone(prior.mean_effect_se, msg='An unconverged fit should not report mean effect standard errors')
        self.assertIsNone(prior.squared_effect, msg='An unconverged fit should not report squared effects')
        self.assertIsNone(prior.squared_effect_se, msg='An unconverged fit should not report squared effect standard errors')

        # A pair rather than a bare None, so that a caller unpacking the two bounds does
        # not raise before it can check them
        ci_lb, ci_ub = prior.squared_effect_ci()

        self.assertIsNone(ci_lb, msg='An unconverged fit should not report a lower bound')
        self.assertIsNone(ci_ub, msg='An unconverged fit should not report an upper bound')

    def test_fit_accepts_an_initial_guess(self):

        # A starting point near the answer has to reach the same place as the default one,
        # which begins at the origin
        prior, converged = self.fitted_prior(init_kappa=jnp.asarray(self.kappa_mle))

        self.assertTrue(converged, msg='The fit did not converge from a supplied starting point')
        self.assertTrue(np.allclose(prior.kappa_hat, self.prior.kappa_hat, atol=1E-2), msg='The starting point changed where the mean contributions landed')
        self.assertTrue(np.allclose(prior.tau_hat, self.prior.tau_hat, atol=1E-2), msg='The starting point changed where the standard deviation contributions landed')

    def test_fit_with_one_set_matches_the_normal_prior(self):

        # A single column of ones puts every gene in one set, which makes the prior mean
        # and the prior standard deviation shared across genes. That is exactly the model
        # NormalPrior fits
        baseline = jnp.asarray(np.ones((self.m, 1)))

        gene_set, converged = self.fitted_prior(X=baseline)

        normal = NormalPrior(self.m, int_points=self.int_points, T=self.T)
        normal.fit(
            self.log_likelihood, max_epochs=2000, init_sigma=self.init_tau, verbose=False
        )

        self.assertTrue(converged, msg='The single-set fit did not converge')
        self.assertAlmostEqual(float(gene_set.kappa_hat[0]), float(normal.mu_hat), places=6, msg='A single gene set should reproduce the normal prior mean')
        self.assertAlmostEqual(float(gene_set.tau_hat[0]), float(normal.sigma_hat), places=6, msg='A single gene set should reproduce the normal prior standard deviation')

    def test_fit_is_invariant_to_a_per_gene_offset(self):

        # Curves only have to be correct up to a per-gene additive constant, so shifting
        # each one by a different amount cannot move the fit
        offset_prior, converged = self.fitted_prior(log_f=self.log_likelihood_offset)

        self.assertTrue(converged, msg='The fit did not converge on offset curves')
        self.assertTrue(np.allclose(offset_prior.kappa_hat, self.prior.kappa_hat, atol=1E-8), msg='A per-gene offset moved the mean contributions')
        self.assertTrue(np.allclose(offset_prior.tau_hat, self.prior.tau_hat, atol=1E-8), msg='A per-gene offset moved the standard deviation contributions')

    def test_fit_is_reproducible(self):

        first, _ = self.fitted_prior()

        self.assertTrue(np.allclose(first.kappa_hat, self.prior.kappa_hat), msg='The fit is not reproducible from a seed')
        self.assertTrue(np.allclose(first.tau_hat, self.prior.tau_hat), msg='The fit is not reproducible from a seed')

    def test_repr_reports_the_number_of_sets(self):

        prior = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)

        self.assertIn('fitted=False', repr(prior), msg='An unfitted prior should say so')
        self.assertIn(f'p={self.p}', repr(self.prior), msg='A fitted prior should report the number of gene sets')


class TestGeneSetPriorSquaredEffectLRT(GeneSetPriorTestCase):

    r'''The likelihood ratio test of each gene set against the null that its members carry no effect.

    The statistic compares the fitted prior of a set against a prior that is a point mass
    at zero, so it asks whether the set carries any effect size at all rather than whether
    it differs from the other sets. Every set of the base fixture carries signal, so every
    statistic here should be large and every p-value small. The sets with no signal are
    covered by `TestGeneSetPriorNoSignal`.

    The fixture is normal against normal, so the integral the fit evaluates numerically is
    a normal marginal and the statistic has a closed form. That is what it is checked
    against, which is an independent path to the same quantity rather than a restatement of
    the scan that produced it.

    Two parameters are tested at once and one is bounded below by zero, so the reference
    distribution is the equal mixture of one and two degrees of freedom rather than two
    degrees of freedom alone. The p-value is returned as its logarithm, since a set of this
    size drives the probability itself to zero.
    '''

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior, cls.converged = cls.fitted_prior()

    def test_fit_stores_a_statistic_for_every_set(self):

        self.assertTrue(self.converged, msg='The fixture should converge')

        self.assertEqual(self.prior.squared_effect_lrt.shape, (self.p,), msg='There should be one statistic per gene set')
        self.assertTrue(np.all(np.isfinite(np.asarray(self.prior.squared_effect_lrt))), msg='Every statistic should be finite')

    def test_the_statistic_is_positive_when_every_set_carries_signal(self):

        # The null is a point mass at zero, so a set whose members have any effect at all
        # is evidence against it
        self.assertTrue(np.all(np.asarray(self.prior.squared_effect_lrt) > 0.0), msg='Every set of the fixture carries signal, so every statistic should be positive')

    def test_the_statistic_matches_the_closed_form(self):

        # The quadrature is the only source of error, since both sides read the same
        # fitted parameters
        self.assertTrue(
            np.allclose(self.prior.squared_effect_lrt, self.lrt_reference(self.prior), rtol=1E-8),
            msg='The statistic does not match the exact marginal'
        )

    def test_the_statistic_sums_over_the_members_of_a_set(self):

        # Each set is its own independent sample, so its statistic is built from its own
        # genes alone and must not pick up any of the others
        reference = self.lrt_reference(self.prior)

        shuffled = np.array([reference[1], reference[2], reference[0]])

        self.assertFalse(
            np.allclose(self.prior.squared_effect_lrt, shuffled, rtol=1E-2),
            msg='The statistics should be attributed to the set the genes belong to'
        )

    def test_the_statistic_ignores_the_padded_genes(self):

        # The last minibatch of an epoch is padded by wrapping the gene indices, so a
        # statistic that ignored the batch mask would count those genes twice
        self.assertNotEqual(self.m % 700, 0, msg='The batch size should not divide the number of genes')

        padded, converged = self.fitted_prior(batch_size=700, init_tau=0.5)

        self.assertTrue(converged, msg='The padded fit should converge')
        self.assertTrue(
            np.allclose(padded.squared_effect_lrt, self.lrt_reference(padded), rtol=1E-8),
            msg='The padded genes are being counted in the statistic'
        )

    def test_the_statistic_accepts_a_matrix_that_is_not_a_jax_array(self):

        # Everywhere else the matrix is used in a product, whose result is a `jax` array that
        # the traced genes of a batch can index. The statistic indexes the matrix itself,
        # so a matrix left as a `numpy` array would reach fancy indexing with a tracer
        numpy_prior, converged = self.fitted_prior(X=self.design)

        self.assertTrue(converged, msg='A `numpy` indicator matrix should fit')
        self.assertTrue(
            np.allclose(numpy_prior.squared_effect_lrt, self.prior.squared_effect_lrt, rtol=1E-10),
            msg='The statistic should not depend on the kind of array the matrix was passed as'
        )

    def test_the_statistic_orders_the_sets(self):

        # The sets are the same size, so the statistic ranks them by the effect size they
        # carry, which is the second uncentered moment of their contribution
        truth = self.kappa**2 + self.tau**2

        self.assertListEqual(
            list(np.argsort(np.asarray(self.prior.squared_effect_lrt))), list(np.argsort(truth)),
            msg='The statistic does not order the sets by the effect size they carry'
        )

    def test_the_statistic_grows_with_the_size_of_a_set(self):

        # The statistic is a sum over the members of a set, so it accumulates evidence
        # with the number of genes rather than measuring an effect size per gene
        # One set of a quarter of the genes and one of the rest. Every fourth gene is
        # taken, so the two sets draw evenly from the three groups of the fixture and
        # differ in their size rather than in what they contain
        member = np.arange(self.m) % 4 == 0

        lopsided = np.zeros((self.m, 2))
        lopsided[member, 0] = 1.0
        lopsided[~member, 1] = 1.0

        prior, converged = self.fitted_prior(X=jnp.asarray(lopsided))

        self.assertTrue(converged, msg='The lopsided fit should converge')

        statistic = np.asarray(prior.squared_effect_lrt)

        self.assertGreater(statistic[1], statistic[0], msg='The larger set should carry the larger statistic')

    def test_the_statistic_is_none_before_a_fit(self):

        prior = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)

        self.assertIsNone(prior.squared_effect_lrt, msg='An unfitted prior should have no statistic')
        self.assertIsNone(prior.squared_effect_log_p, msg='An unfitted prior should have no p-value')

    def test_the_statistic_is_none_without_convergence(self):

        prior = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)

        with warnings.catch_warnings():

            warnings.simplefilter('ignore', RuntimeWarning)

            converged = prior.fit(
                self.log_likelihood, self.X, max_epochs=1, init_tau=self.init_tau, verbose=False
            )

        self.assertFalse(converged, msg='A single epoch should not converge')

        # The parameters are only meaningful at a stationary point, and so is a statistic
        # built from them
        self.assertIsNone(prior.squared_effect_lrt, msg='A fit that did not converge should store no statistic')
        self.assertIsNone(prior.squared_effect_log_p, msg='A fit that did not converge should report no p-value')

    def test_the_statistic_is_invariant_to_a_per_gene_offset(self):

        # A likelihood scaled by a constant per gene cancels between the alternative and
        # the null, so an offset that the log evidence ignores must not reach the statistic
        offset_prior, converged = self.fitted_prior(log_f=self.log_likelihood_offset)

        self.assertTrue(converged, msg='The offset fit should converge')
        self.assertTrue(
            np.allclose(offset_prior.squared_effect_lrt, self.prior.squared_effect_lrt, rtol=1E-6),
            msg='A per-gene offset should cancel out of the statistic'
        )

    def test_the_log_p_value_is_reported_for_every_set(self):

        self.assertEqual(self.prior.squared_effect_log_p.shape, (self.p,), msg='There should be one p-value per gene set')
        self.assertTrue(np.all(np.isfinite(np.asarray(self.prior.squared_effect_log_p))), msg='Every p-value of the fixture should be finite')

    def test_the_log_p_value_is_not_the_product_of_the_tails(self):

        # The two tails are weighted and then added as probabilities, which on the log
        # scale is a log-sum-exp and not a sum. Adding the logs would report the product
        statistic = np.array([0.0, 1.0, 5.0])

        probe = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)
        probe.squared_effect_lrt = jnp.asarray(statistic)

        product = np.log(0.5) + sp.stats.chi2.logsf(statistic, df=1) \
            + np.log(0.5) + sp.stats.chi2.logsf(statistic, df=2)

        self.assertFalse(
            np.allclose(probe.squared_effect_log_p, product, rtol=1E-6),
            msg='The tails should be mixed rather than multiplied'
        )

        # A statistic of zero is where the two part company most plainly, since the
        # mixture leaves the whole mass in the tail and the product only a quarter of it
        self.assertAlmostEqual(float(probe.squared_effect_log_p[0]), 0.0, places=12, msg='A statistic of zero should have a p-value of one')
        self.assertAlmostEqual(float(product[0]), np.log(0.25), places=12, msg='The product would report a quarter')

    def test_the_log_p_value_is_not_the_geometric_mean_of_the_tails(self):

        # Averaging the two logs reports the geometric mean of the tails, which sits below
        # the mixture and so rejects more often than the nominal rate. The two only
        # separate where the tails differ by enough to matter, so a small statistic is
        # where a test can tell them apart
        statistic = np.array([1.0, 3.841, 10.0])

        probe = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)
        probe.squared_effect_lrt = jnp.asarray(statistic)

        averaged = 0.5 * sp.stats.chi2.logsf(statistic, df=1) \
            + 0.5 * sp.stats.chi2.logsf(statistic, df=2)

        log_p = np.asarray(probe.squared_effect_log_p)

        self.assertFalse(
            np.allclose(log_p, averaged, rtol=1E-6),
            msg='The tails should be mixed rather than averaged on the log scale'
        )

        self.assertTrue(np.all(averaged < log_p), msg='The geometric mean of the tails should sit below the mixture')

    def test_the_log_p_value_is_a_log_probability(self):

        log_p = np.asarray(self.prior.squared_effect_log_p)

        self.assertTrue(np.all(np.isfinite(log_p)), msg='Every log p-value should be finite')
        self.assertTrue(np.all(log_p <= 0.0), msg='A log p-value should be at most zero')

        # A p-value of one is the most the reference can leave in the tail
        probe = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)
        probe.squared_effect_lrt = jnp.linspace(0.0, 50.0, 501)

        self.assertTrue(np.all(np.asarray(probe.squared_effect_log_p) <= 0.0), msg='A log p-value should be at most zero over the whole range')

    def test_the_log_p_value_is_significant_when_every_set_carries_signal(self):

        # Every set of the fixture carries signal over hundreds of genes, so the evidence
        # against a point mass at zero is overwhelming
        self.assertTrue(
            np.all(np.asarray(self.prior.squared_effect_log_p) < np.log(1E-10)),
            msg='Every set of the fixture should be significant'
        )

    def test_the_log_p_value_survives_a_statistic_that_underflows(self):

        # This is why the p-value is reported on the log scale, and why the two tails are
        # written in closed form rather than read off a survival function. The fixture
        # itself reaches a statistic in the thousands, whose probability is not
        # representable and whose survival function is therefore not either
        log_p = np.asarray(self.prior.squared_effect_log_p)

        self.assertTrue(np.all(np.asarray(self.prior.squared_effect_lrt) > 1E3), msg='The fixture should reach a statistic whose p-value underflows')
        self.assertFalse(np.any(np.exp(log_p)), msg='The p-values of the fixture should not be representable')
        self.assertTrue(np.all(np.isfinite(log_p)), msg='A statistic whose p-value underflows should still have a finite log p-value')

    def test_the_log_p_value_is_finite_for_any_statistic(self):

        # A survival function read as the log of a probability gives up at a few thousand,
        # which is where the sets with the most signal are, so the whole range has to work
        probe = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)
        probe.squared_effect_lrt = jnp.asarray(np.array([1E3, 1E4, 1E6, 1E8]))

        log_p = np.asarray(probe.squared_effect_log_p)

        self.assertTrue(np.all(np.isfinite(log_p)), msg='The log p-value should be finite for any statistic')

        # The tail on two degrees of freedom dominates once the statistic is large, so the
        # mixture approaches half of that tail from above, the gap being what the tail on
        # one degree of freedom still contributes
        asymptote = -1E8 / 2 + np.log(0.5)

        self.assertTrue(np.allclose(log_p[-1], asymptote, rtol=1E-9), msg='A large statistic should be carried by the tail on two degrees of freedom')
        self.assertGreater(float(log_p[-1]), asymptote, msg='The tail on one degree of freedom should still add to the mixture')

    def test_the_log_p_value_matches_the_mixture_where_it_is_representable(self):

        # The closed forms of the two tails have to agree with the survival functions over
        # the range where those can be evaluated at all
        statistic = np.array([0.0, 0.5, 1.0, 3.841, 10.0, 50.0, 300.0, 950.0, 1400.0])

        probe = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)
        probe.squared_effect_lrt = jnp.asarray(statistic)

        reference = self.mixture_log_p(statistic)

        self.assertTrue(np.all(np.isfinite(reference)), msg='The reference should be finite over this range')
        self.assertTrue(
            np.allclose(probe.squared_effect_log_p, reference, rtol=1E-10, atol=1E-10),
            msg='The closed forms do not match the chi-squared survival functions'
        )

    def test_the_log_p_value_falls_with_the_statistic(self):

        probe = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)
        probe.squared_effect_lrt = jnp.linspace(0.0, 500.0, 1001)

        log_p = np.asarray(probe.squared_effect_log_p)

        self.assertTrue(np.all(np.diff(log_p) <= 1E-12), msg='More evidence should not raise the p-value')

    def test_a_statistic_of_zero_has_a_p_value_of_one(self):

        # No evidence against the null leaves the whole mass of the reference in the tail
        probe = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)
        probe.squared_effect_lrt = jnp.zeros(self.p)

        self.assertTrue(
            np.allclose(np.asarray(probe.squared_effect_log_p), 0.0, atol=1E-12),
            msg='A statistic of zero should have a p-value of one'
        )

    def test_a_statistic_below_zero_has_a_p_value_of_one(self):

        # The alternative is evaluated where the joint fit came to rest rather than at the
        # maximizer of each set on its own, and the descent stops at a tolerance, so a set
        # with nothing to find can score a little below the null it contains. That is an
        # absence of evidence against the null, not evidence for it, and it must not
        # become a NaN by way of the square root in the tail on one degree of freedom
        probe = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)
        probe.squared_effect_lrt = jnp.asarray(np.array([-1E-12, -8.4E-3, -1.0, -50.0]))

        log_p = np.asarray(probe.squared_effect_log_p)

        self.assertTrue(np.all(np.isfinite(log_p)), msg='A statistic below zero should not give a NaN p-value')
        self.assertTrue(np.allclose(log_p, 0.0, atol=1E-12), msg='A statistic below zero should have a p-value of one')

    def test_the_log_p_value_is_finite_across_the_whole_range(self):

        # The tails are built from a square root and an exponential, which fail on
        # different sides, so the range is swept rather than sampled at a few points
        probe = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)
        probe.squared_effect_lrt = jnp.linspace(-100.0, 1E4, 5001)

        log_p = np.asarray(probe.squared_effect_log_p)

        self.assertTrue(np.all(np.isfinite(log_p)), msg='The log p-value should be finite across the whole range')
        self.assertTrue(np.all(log_p <= 0.0), msg='A log p-value should be at most zero across the whole range')
        self.assertTrue(np.all(np.diff(log_p) <= 1E-12), msg='More evidence should not raise the p-value, including through zero')

    def test_the_reference_distribution_is_the_boundary_mixture(self):

        # Half of the mass is on one degree of freedom, which is the case where the width
        # comes to rest on the boundary and only the mean is free. Using two degrees of
        # freedom alone would overstate the tail
        probe = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)
        probe.squared_effect_lrt = jnp.asarray(np.array([1.0, 5.0, 20.0]))

        log_p = np.asarray(probe.squared_effect_log_p)

        chi2_1 = sp.stats.chi2.logsf(np.array([1.0, 5.0, 20.0]), df=1)
        chi2_2 = sp.stats.chi2.logsf(np.array([1.0, 5.0, 20.0]), df=2)

        self.assertTrue(np.all(log_p < chi2_2), msg='The mixture should have a lighter tail than two degrees of freedom')
        self.assertTrue(np.all(log_p > chi2_1), msg='The mixture should have a heavier tail than one degree of freedom')


class TestGeneSetPriorFloor(GeneSetPriorTestCase):

    r'''The floor on the standard deviation contributions, and what resting on it costs.

    A contribution can only widen the prior of its members, so the null hypothesis that a
    set carries no width of its own is a contribution of zero, which lies on the boundary
    of the parameter space. A set with no signal is therefore expected to land on the
    floor rather than near it.

    The floor is exercised here by raising it above the width of one set of the fixture
    rather than by removing that set's signal, which keeps the realization and the
    reference estimates of the other two sets exactly as they are. The narrowest set has a
    width of 0.4 and the other two 0.9 and 0.6, so a floor of 0.5 pins the first and
    leaves the others free.
    '''

    RAISED_FLOOR = 0.5

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior, cls.converged = cls.fitted_prior(
            tau_floor=cls.RAISED_FLOOR, init_tau=0.8
        )

        # The set whose true width falls below the raised floor
        cls.pinned = int(np.argmin(cls.tau))

    def test_the_raised_floor_is_retained(self):

        self.assertAlmostEqual(self.prior.tau_floor, self.RAISED_FLOOR, places=12, msg='The raised floor was not retained')

    def test_fit_converges_with_a_set_on_the_floor(self):

        # This is the whole point of restricting the convergence check to the free
        # contributions. The pinned width has a vanishing gradient and a vanishing
        # information, so leaving it in the joint Hessian would make the Cholesky fail and
        # no set would ever converge
        self.assertTrue(self.converged, msg='A set resting on the floor should not stop the fit from converging')

    def test_fit_reports_which_sets_reached_the_floor(self):

        floored = np.asarray(self.prior.tau_floored)

        self.assertEqual(floored.dtype, np.dtype(bool), msg='The floor flags should be boolean')
        self.assertEqual(floored.shape, (self.p,), msg='There should be one floor flag per gene set')

        expected = self.tau < self.RAISED_FLOOR

        self.assertListEqual(list(floored), list(expected), msg='The floor flags do not name the sets whose widths fall below the floor')

    def test_the_floor_bounds_every_contribution(self):

        # The projection is applied to the parameter after every step, so the bound holds
        # at the estimate and not merely in the limit
        self.assertTrue(
            np.all(np.asarray(self.prior.tau_hat) >= self.RAISED_FLOOR - 1E-8),
            msg='Every contribution should be at least the floor'
        )

    def test_a_pinned_contribution_rests_exactly_on_the_floor(self):

        # Clipping the parameter, rather than reparameterizing as the floor plus an
        # exponential, is what lets a set reach the floor in finitely many steps. Under the
        # reparameterization the boundary would only be approached as the parameter went to
        # negative infinity, so this equality is the property that makes it detectable
        self.assertAlmostEqual(
            float(self.prior.tau_hat[self.pinned]), self.RAISED_FLOOR, places=8,
            msg='A pinned contribution should sit on the floor rather than near it'
        )
        self.assertAlmostEqual(
            float(self.prior.theta_hat[self.p + self.pinned]), float(np.log(self.RAISED_FLOOR)),
            places=8, msg='The stored parameter of a pinned set should be the log of the floor'
        )

    def test_the_free_sets_are_unmoved_by_the_floor(self):

        # A floor that binds on one set must not move the others, since the contributions
        # of a partition are estimated from disjoint samples
        free = ~np.asarray(self.prior.tau_floored)

        self.assertTrue(
            np.allclose(np.asarray(self.prior.tau_hat)[free], self.tau_mle[free], atol=2E-2),
            msg='A floor binding on one set moved the free standard deviation contributions'
        )
        self.assertTrue(
            np.allclose(np.asarray(self.prior.kappa_hat)[free], self.kappa_mle[free], atol=2E-2),
            msg='A floor binding on one set moved the free mean contributions'
        )

    def test_a_pinned_set_keeps_its_mean(self):

        # A set whose width is zero still has its mean identified by the location of its
        # members, which is why the means are never excluded from the convergence check
        self.assertAlmostEqual(
            float(self.prior.kappa_hat[self.pinned]), self.kappa_mle[self.pinned],
            delta=5E-2, msg='A pinned set should still recover the mean of its members'
        )

    def test_a_pinned_width_has_no_standard_error(self):

        # The derivative that maps the variance of the parameter back to the width carries
        # a factor of the width itself, so it vanishes on the floor. Reporting zero there
        # would read as a width known exactly, when in fact nothing two-sided is identified
        tau_se = np.asarray(self.prior.tau_se)
        floored = np.asarray(self.prior.tau_floored)

        self.assertTrue(np.all(np.isnan(tau_se[floored])), msg='A pinned width should report a NaN standard error rather than zero')
        self.assertTrue(np.all(np.isfinite(tau_se[~floored])), msg='A free width should still report a finite standard error')
        self.assertTrue(np.all(tau_se[~floored] > 0.0), msg='A free width should report a positive standard error')

    def test_a_pinned_set_has_no_squared_effect_standard_error(self):

        # The width enters the second moment, so its standard error is not defined for a
        # set on the floor either
        squared_effect_se = np.asarray(self.prior.squared_effect_se)
        floored = np.asarray(self.prior.tau_floored)

        self.assertTrue(np.all(np.isnan(squared_effect_se[floored])), msg='A pinned set should report a NaN squared effect standard error')
        self.assertTrue(np.all(np.isfinite(squared_effect_se[~floored])), msg='A free set should still report a finite squared effect standard error')

    def test_a_pinned_set_has_no_squared_effect_interval(self):

        # The interval is built from the same standard error, so the masking carries
        # through to it rather than being silently dropped by the exponential
        ci_lb, ci_ub = self.prior.squared_effect_ci()

        ci_lb, ci_ub = np.asarray(ci_lb), np.asarray(ci_ub)
        floored = np.asarray(self.prior.tau_floored)

        self.assertTrue(np.all(np.isnan(ci_lb[floored])), msg='A pinned set should report a NaN lower bound')
        self.assertTrue(np.all(np.isnan(ci_ub[floored])), msg='A pinned set should report a NaN upper bound')

        self.assertTrue(np.all(np.isfinite(ci_lb[~floored])), msg='A free set should still report a finite lower bound')
        self.assertTrue(np.all(np.isfinite(ci_ub[~floored])), msg='A free set should still report a finite upper bound')
        self.assertTrue(np.all(ci_lb[~floored] < ci_ub[~floored]), msg='A free set should report an ordered interval')

    def test_a_pinned_set_still_has_a_statistic(self):

        # A width of zero is the null for a width, but the mean of the set is still
        # identified, so there is still a test of whether the set carries any effect
        self.assertTrue(np.isfinite(float(self.prior.squared_effect_lrt[self.pinned])), msg='A pinned set should still have a statistic')
        self.assertTrue(np.isfinite(float(self.prior.squared_effect_log_p[self.pinned])), msg='A pinned set should still have a p-value')

    def test_a_pinned_set_is_tested_against_its_own_mean(self):

        # The prior of a pinned set is a point mass at its mean, so its marginal is the
        # noise distribution shifted there rather than one widened by its own contribution
        self.assertTrue(
            np.allclose(self.prior.squared_effect_lrt, self.lrt_reference(self.prior), rtol=1E-8),
            msg='The statistic of a pinned set does not use the point mass at its mean'
        )

    def test_a_pinned_set_is_not_tested_against_an_integrated_prior(self):

        # The width resting on the floor is not zero but the resolution of the quadrature,
        # so integrating against it rather than collapsing to the mean is a different
        # number, and the one that would be wrong
        floored = np.asarray(self.prior.tau_floored)

        kappa = float(self.prior.kappa_hat[self.pinned])
        tau = float(self.prior.tau_hat[self.pinned])

        members = self.beta_hat[self.group == self.pinned]

        widened = 2 * (
            sp.stats.norm.logpdf(members, kappa, np.sqrt(tau**2 + self.se**2)).sum()
            - sp.stats.norm.logpdf(members, 0.0, self.se).sum()
        )

        self.assertTrue(floored[self.pinned], msg='The fixture should pin the narrowest set')
        self.assertNotAlmostEqual(
            float(self.prior.squared_effect_lrt[self.pinned]), widened, places=3,
            msg='A pinned set should not be tested against a prior integrated over the floor'
        )

    def test_the_free_sets_keep_their_statistics_under_the_floor(self):

        # Raising the floor pins one set and must leave the test of the others alone
        free = ~np.asarray(self.prior.tau_floored)

        unfloored, converged = self.fitted_prior()

        self.assertTrue(converged, msg='The unfloored fixture should converge')
        self.assertTrue(
            np.allclose(
                np.asarray(self.prior.squared_effect_lrt)[free],
                np.asarray(unfloored.squared_effect_lrt)[free],
                rtol=1E-3
            ),
            msg='The floor should not move the statistics of the free sets'
        )

    def test_a_pinned_set_keeps_its_mean_standard_error(self):

        # The mean is free for every set, so its standard error survives the masking. A
        # pinned set is still reportable, just one-sided in its width
        kappa_se = np.asarray(self.prior.kappa_se)

        self.assertTrue(np.all(np.isfinite(kappa_se)), msg='Every mean should report a finite standard error')
        self.assertTrue(np.all(kappa_se > 0.0), msg='Every mean should report a positive standard error')

        self.assertTrue(np.all(np.isfinite(np.asarray(self.prior.mean_effect_se))), msg='Every mean effect should report a finite standard error')

    def test_the_information_is_masked_only_where_it_is_singular(self):

        # Only the free block is inverted, and the rows and columns of the pinned widths
        # are left unset, so the mask is exactly the pinned coordinates
        inv_obs_info = np.asarray(self.prior.inv_obs_info)
        floored = np.asarray(self.prior.tau_floored)

        expected = np.zeros((2 * self.p, 2 * self.p), dtype=bool)
        pinned_indices = self.p + np.flatnonzero(floored)

        expected[pinned_indices, :] = True
        expected[:, pinned_indices] = True

        np.testing.assert_array_equal(
            np.isnan(inv_obs_info), expected,
            err_msg='The inverse observed information is not masked exactly on the pinned coordinates'
        )

    def test_the_free_information_matches_the_unfloored_fit(self):

        # Inverting the free block on its own is not the same operation as inverting the
        # whole matrix and reading the free entries, so this checks that the free standard
        # errors are still the ones a fit with a slack floor would report. The sets
        # partition the genes, so the information is block diagonal and the two agree
        default, converged = self.fitted_prior()

        self.assertTrue(converged, msg='The comparison fit did not converge')

        free = ~np.asarray(self.prior.tau_floored)

        self.assertTrue(
            np.allclose(
                np.asarray(self.prior.kappa_se)[free], np.asarray(default.kappa_se)[free],
                rtol=5E-2
            ),
            msg='Masking the pinned coordinates changed the free mean standard errors'
        )
        self.assertTrue(
            np.allclose(
                np.asarray(self.prior.tau_se)[free], np.asarray(default.tau_se)[free],
                rtol=5E-2
            ),
            msg='Masking the pinned coordinates changed the free width standard errors'
        )

    def test_fit_warns_about_a_set_on_the_floor(self):

        prior = GeneSetPrior(
            self.m, int_points=self.int_points, T=self.T, tau_floor=self.RAISED_FLOOR
        )

        with self.assertWarns(RuntimeWarning, msg='A set reaching the floor should warn') as raised:
            converged = self.fit_verbosely(prior, init_tau=0.8)

        self.assertTrue(converged, msg='The warning should accompany a converged fit')

        message = str(raised.warning)

        self.assertIn(str(self.pinned), message, msg='The warning should name the gene set that reached the floor')
        self.assertIn('boundary', message, msg='The warning should say the estimate is a boundary estimate rather than a failure')

    def test_a_quiet_fit_still_warns_about_the_floor(self):

        # The verbose flag governs the progress bar, which is a running report of an
        # optimization, and not the boundary warning, which is a statement about the
        # estimates the fit came back with. A caller who silenced the progress bar still
        # needs to be told that a contribution came to rest on the boundary, since that is
        # what makes its width an upper bound rather than an estimate
        prior = GeneSetPrior(
            self.m, int_points=self.int_points, T=self.T, tau_floor=self.RAISED_FLOOR
        )

        with warnings.catch_warnings(record=True) as caught:

            warnings.simplefilter('always')

            converged = prior.fit(
                self.log_likelihood, self.X, max_epochs=2000, init_tau=0.8, verbose=False
            )

        self.assertTrue(converged, msg='The quiet fit did not converge')

        raised = [entry for entry in caught if issubclass(entry.category, RuntimeWarning)]

        self.assertEqual(len(raised), 1, msg='A quiet fit should still warn about the floor')
        self.assertIn(f'{self.RAISED_FLOOR:.4g}', str(raised[0].message), msg='The warning should name the floor that was reached')
        self.assertIn(str(self.pinned), str(raised[0].message), msg='The warning should name the set that reached the floor')

        self.assertTrue(bool(np.any(np.asarray(prior.tau_floored))), msg='A quiet fit should still record which sets reached the floor')

    def test_a_slack_floor_does_not_move_the_fit(self):

        # The widths of these sets sit well above both floors, so lowering the floor cannot
        # move the optimum. This is what makes the default fixture's estimates data-driven
        lowered, converged = self.fitted_prior(floor_scale=1.0)
        default, _ = self.fitted_prior()

        self.assertTrue(converged, msg='The fit did not converge with a lowered floor')

        self.assertTrue(np.allclose(lowered.tau_hat, default.tau_hat, atol=2E-2), msg='A slack floor should not move the standard deviation contributions')
        self.assertTrue(np.allclose(lowered.kappa_hat, default.kappa_hat, atol=2E-2), msg='A slack floor should not move the mean contributions')

        self.assertFalse(bool(np.any(np.asarray(lowered.tau_floored))), msg='A slack floor should leave no set pinned')

    def test_the_floor_tolerance_widens_what_counts_as_pinned(self):

        # A width is counted as pinned once its parameter is within floor_atol of the log
        # of the floor, so a tolerance wide enough to cover the gap up to the next set
        # pulls that set in too. The middle set sits at 0.6 against a floor of 0.5
        gap = float(np.log(np.sort(self.tau)[1]) - np.log(self.RAISED_FLOOR))

        widened, converged = self.fitted_prior(
            tau_floor=self.RAISED_FLOOR, init_tau=0.8, floor_atol=gap + 0.05
        )

        self.assertTrue(converged, msg='The fit did not converge with a widened floor tolerance')

        self.assertGreater(
            int(np.sum(np.asarray(widened.tau_floored))),
            int(np.sum(np.asarray(self.prior.tau_floored))),
            msg='A wider floor tolerance should count more sets as pinned'
        )


class TestGeneSetPriorNoSignal(GeneSetPriorTestCase):

    r'''Gene sets whose members have no effect at all, which drive the prior to a point.

    The genes of a signal-free set have an effect size of exactly zero, so the marginal of
    that set is the noise distribution alone and its maximum likelihood width is zero.
    That is the boundary of the parameter space, so the fit comes to rest on the floor
    rather than converging to an interior point.

    Two cases are separated here. A signal-free set alongside sets that do carry signal is
    a boundary estimate, and the informative sets have to converge anyway, which is the
    behavior the active set in the convergence check exists for. A fixture in which no set
    carries signal leaves the whole prior a point mass with nothing identified, and is
    reported as a failure to converge instead.

    The floor is set explicitly rather than derived, so that the width a signal-free set
    would otherwise wander to by sampling noise is well below it and the fixture does not
    depend on the resolution of the quadrature.
    '''

    FLOOR = 0.2

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        # The first two sets keep the signal of the base fixture and the third has none,
        # so its genes have an effect size of exactly zero
        cls.quiet_set = 2

        cls.quiet_beta = cls.generator.normal(
            cls.design @ cls.kappa, cls.design @ cls.tau
        )
        cls.quiet_beta[cls.group == cls.quiet_set] = 0.0

        cls.quiet_beta_hat = cls.generator.normal(cls.quiet_beta, cls.se)
        cls.quiet_beta_hat_jnp = jnp.asarray(cls.quiet_beta_hat)

        # A fixture in which nothing anywhere has an effect
        cls.silent_beta_hat_jnp = jnp.asarray(cls.generator.normal(0.0, cls.se, cls.m))

        cls.prior, cls.converged = cls.fitted_prior(
            log_f=cls.quiet_log_likelihood, tau_floor=cls.FLOOR, init_tau=0.5
        )

    @classmethod
    def quiet_log_likelihood(cls, beta_grid, gene_mask=None):

        if gene_mask is None:
            gene_mask = jnp.arange(cls.m)

        return jsp.stats.norm.logpdf(
            cls.quiet_beta_hat_jnp[gene_mask].reshape(-1, 1),
            loc=beta_grid.reshape(1, -1), scale=cls.se
        )

    @classmethod
    def silent_log_likelihood(cls, beta_grid, gene_mask=None):

        if gene_mask is None:
            gene_mask = jnp.arange(cls.m)

        return jsp.stats.norm.logpdf(
            cls.silent_beta_hat_jnp[gene_mask].reshape(-1, 1),
            loc=beta_grid.reshape(1, -1), scale=cls.se
        )

    def test_fit_converges_despite_a_signal_free_set(self):

        # The signal-free set pins, and the informative sets still reach a stationary
        # point. Before the convergence check was restricted to the free contributions,
        # one dead set left the joint Hessian singular and nothing converged at all
        self.assertTrue(self.converged, msg='A signal-free set should not stop the informative sets from converging')

        self.assertIsNotNone(self.prior.theta_hat, msg='A converged fit should store estimates')
        self.assertIsNotNone(self.prior.inv_obs_info, msg='A converged fit should store standard errors')

    def test_fit_pins_only_the_signal_free_set(self):

        floored = np.asarray(self.prior.tau_floored)

        expected = np.arange(self.p) == self.quiet_set

        self.assertListEqual(list(floored), list(expected), msg='Exactly the signal-free set should rest on the floor')

    def test_the_signal_free_set_rests_on_the_floor(self):

        self.assertAlmostEqual(
            float(self.prior.tau_hat[self.quiet_set]), self.FLOOR, places=8,
            msg='The signal-free set should rest on the floor'
        )

    def test_the_informative_sets_recover_their_widths(self):

        # The informative sets are unaffected by the set that pinned, since a partition
        # estimates each set from its own genes
        informative = np.arange(self.p) != self.quiet_set

        self.assertTrue(
            np.all(np.asarray(self.prior.tau_hat)[informative] > 1.5 * self.FLOOR),
            msg='The informative sets should sit well above the floor'
        )

        order = np.argsort(np.asarray(self.prior.tau_hat)[informative])

        self.assertListEqual(
            list(order), list(np.argsort(self.tau[informative])),
            msg='The informative sets should be ordered by their true standard deviation'
        )

    def test_the_signal_free_set_still_has_a_mean(self):

        # Its genes are all exactly zero, so the mean of the set is identified and is zero,
        # even though its width is not identified. This is why the means stay in the
        # convergence check
        self.assertAlmostEqual(
            float(self.prior.kappa_hat[self.quiet_set]), 0.0, delta=5E-2,
            msg='The signal-free set should recover a mean of zero'
        )

        kappa_se = np.asarray(self.prior.kappa_se)

        self.assertTrue(np.all(np.isfinite(kappa_se)), msg='Every mean should report a finite standard error')
        self.assertLess(
            abs(float(self.prior.kappa_hat[self.quiet_set])),
            4 * float(kappa_se[self.quiet_set]),
            msg='The mean of the signal-free set should be within its own standard error of zero'
        )

    def test_the_signal_free_set_reports_no_width_standard_error(self):

        tau_se = np.asarray(self.prior.tau_se)

        self.assertTrue(np.isnan(tau_se[self.quiet_set]), msg='The signal-free set should report a NaN width standard error')
        self.assertTrue(
            np.all(np.isfinite(tau_se[np.arange(self.p) != self.quiet_set])),
            msg='The informative sets should report finite width standard errors'
        )

    def test_the_signal_free_set_has_a_small_statistic(self):

        # The genes of the signal-free set have an effect size of exactly zero, which is
        # the null the statistic tests, so it should find little to report there while the
        # informative sets are overwhelming
        statistic = np.asarray(self.prior.squared_effect_lrt)

        self.assertLess(statistic[self.quiet_set], 20.0, msg='A set whose members have no effect should have a small statistic')

        informative = np.delete(statistic, self.quiet_set)

        self.assertTrue(np.all(informative > 100.0 * statistic[self.quiet_set]), msg='The informative sets should dominate the signal-free one')

    def test_the_signal_free_set_is_not_significant(self):

        log_p = np.asarray(self.prior.squared_effect_log_p)

        self.assertGreater(float(log_p[self.quiet_set]), np.log(1E-3), msg='A set whose members have no effect should not be significant')

        informative = np.delete(log_p, self.quiet_set)

        self.assertTrue(np.all(informative < np.log(1E-10)), msg='The informative sets should be significant')

    def test_the_signal_free_set_matches_the_closed_form(self):

        # The signal-free set rests on the floor, so its prior is a point mass at its mean
        # and its marginal is the noise distribution shifted there
        self.assertTrue(
            np.allclose(
                self.prior.squared_effect_lrt,
                self.lrt_reference(self.prior, observations=self.quiet_beta_hat),
                rtol=1E-8
            ),
            msg='The statistic of a signal-free set does not match the exact marginal'
        )

    def test_a_fixture_with_no_signal_anywhere_reports_no_statistic(self):

        # Nothing is identified when the whole prior is a point mass, so there is no
        # stationary point to build a statistic at
        prior = GeneSetPrior(self.m, int_points=self.int_points, T=self.T, tau_floor=self.FLOOR)

        with warnings.catch_warnings():

            warnings.simplefilter('ignore', RuntimeWarning)

            converged = prior.fit(
                self.silent_log_likelihood, self.X, max_epochs=2000, init_tau=0.5, verbose=False
            )

        self.assertFalse(converged, msg='A fixture with no signal anywhere should not converge')

        self.assertIsNone(prior.squared_effect_lrt, msg='A fit that did not converge should store no statistic')
        self.assertIsNone(prior.squared_effect_log_p, msg='A fit that did not converge should report no p-value')

    def test_fit_warns_about_the_signal_free_set(self):

        prior = GeneSetPrior(
            self.m, int_points=self.int_points, T=self.T, tau_floor=self.FLOOR
        )

        with self.assertWarns(RuntimeWarning, msg='A signal-free set should warn') as raised:
            self.fit_verbosely(prior, log_f=self.quiet_log_likelihood, init_tau=0.5)

        self.assertIn(str(self.quiet_set), str(raised.warning), msg='The warning should name the signal-free set')

    def test_a_fixture_with_no_signal_anywhere_does_not_converge(self):

        # Every width reaches the floor, so the prior is a point mass and there is nothing
        # to report. This is the case a caller has to be told about rather than handed a
        # degenerate fit
        prior = GeneSetPrior(
            self.m, int_points=self.int_points, T=self.T, tau_floor=self.FLOOR
        )

        with warnings.catch_warnings():

            warnings.simplefilter('ignore', RuntimeWarning)

            converged = prior.fit(
                self.silent_log_likelihood, self.X, max_epochs=2000, init_tau=0.5,
                verbose=False
            )

        self.assertFalse(converged, msg='A prior collapsed to a point mass should not report convergence')

        self.assertIsNone(prior.theta_hat, msg='A collapsed fit should store no estimates')
        self.assertIsNone(prior.inv_obs_info, msg='A collapsed fit should store no standard errors')
        self.assertIsNone(prior.tau_floored, msg='A collapsed fit should store no floor flags')

    def test_a_fixture_with_no_signal_anywhere_warns(self):

        prior = GeneSetPrior(
            self.m, int_points=self.int_points, T=self.T, tau_floor=self.FLOOR
        )

        with self.assertWarns(RuntimeWarning, msg='A collapsed prior should warn') as raised:
            self.fit_verbosely(prior, log_f=self.silent_log_likelihood, init_tau=0.5)

        message = str(raised.warning)

        self.assertIn('point mass', message, msg='The warning should say the prior collapsed to a point mass')
        self.assertIn('nothing is identified', message, msg='The warning should say nothing is identified')

    def test_a_fixture_with_no_signal_anywhere_returns_diagnostics(self):

        # The diagnostics describe what the optimizer did and are returned whether or not
        # the fit converged, so they survive the collapse
        prior = GeneSetPrior(
            self.m, int_points=self.int_points, T=self.T, tau_floor=self.FLOOR
        )

        with warnings.catch_warnings():

            warnings.simplefilter('ignore', RuntimeWarning)

            converged, sgd_diagnostics = prior.fit(
                self.silent_log_likelihood, self.X, max_epochs=2000, init_tau=0.5,
                diagnostics=True, verbose=False
            )

        self.assertFalse(converged, msg='A prior collapsed to a point mass should not report convergence')
        self.assertGreater(len(sgd_diagnostics.loss), 0, msg='The diagnostics should describe the iterations that ran')

    def test_posterior_inference_on_a_set_resting_on_the_floor(self):

        # The prior of the pinned set is as narrow as the floor allows, so its members are
        # shrunk almost all the way onto the mean of their set
        post_means, ci_lb, ci_ub, _ = self.summaries(
            self.prior, log_f=self.quiet_log_likelihood
        )

        post_means = np.asarray(post_means)

        self.assertTrue(np.all(np.isfinite(post_means)), msg='The posterior means are not finite')
        self.assertTrue(np.all(np.asarray(ci_lb) <= np.asarray(ci_ub)), msg='Credible interval lower bounds should be less than upper bounds')

        members = self.group == self.quiet_set
        predicted = float(self.prior.kappa_hat[self.quiet_set])

        # The retained fraction of the observation is the prior variance over the total,
        # which the floor makes small
        retained = self.FLOOR**2 / (self.FLOOR**2 + self.se**2)

        self.assertLess(retained, 0.4, msg='The floor should leave the pinned set heavily shrunk')
        self.assertTrue(
            np.allclose(
                post_means[members],
                predicted + retained * (self.quiet_beta_hat[members] - predicted),
                atol=2E-2
            ),
            msg='The pinned set is not shrunk by the conjugate fraction its floored prior implies'
        )


class TestGeneSetPriorPosteriorInference(GeneSetPriorTestCase):

    r'''Posterior inference against the closed-form posterior of the fitted prior.

    A normal prior against a normal likelihood is conjugate, so every summary is available
    exactly and the numerical integration can be checked against it rather than against an
    invariant alone. The posterior is continuous, so it places no mass at zero and there is
    no local false discovery rate to report.
    '''

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior, _ = cls.fitted_prior()

    def test_posterior_info(self):

        self.summaries(self.prior)

        results = self.prior.posterior_info

        self.assertEqual(
            results.columns.tolist(),
            ['beta_pm', 'beta_ci_lb', 'beta_ci_ub', 'beta_lfsr', 'beta_s'],
            msg='The posterior frame has the wrong columns'
        )
        self.assertEqual(results.shape[0], self.m, msg='The posterior frame should have one row per gene')

        # The frame is lined up against the caller's own table by position, so every row
        # has to stay with the gene it came from
        np.testing.assert_allclose(results.beta_pm.values, np.asarray(self.prior.post_means), err_msg='The posterior means are out of order')
        np.testing.assert_allclose(results.beta_ci_lb.values, np.asarray(self.prior.ci_lb), err_msg='The lower bounds are out of order')
        np.testing.assert_allclose(results.beta_ci_ub.values, np.asarray(self.prior.ci_ub), err_msg='The upper bounds are out of order')
        np.testing.assert_allclose(results.beta_lfsr.values, np.asarray(self.prior.lfsr), err_msg='The local false sign rates are out of order')

    def test_posterior_info_before_posterior_inference(self):

        prior = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)

        self.assertIsNone(prior.posterior_info, msg='A prior should report no posterior frame until posterior inference')

    def test_posterior_inference_requires_a_fit(self):

        prior = GeneSetPrior(self.m, int_points=self.int_points, T=self.T)

        with self.assertRaises(RuntimeError, msg='Posterior inference before fitting should raise'):
            prior.posterior_inference(self.log_likelihood, self.X)

    def test_posterior_inference(self):

        summaries = self.summaries(self.prior)

        self.assertEqual(len(summaries), 4, msg='Posterior inference should store four summaries')

        for summary in summaries:
            self.assertIsNotNone(summary, msg='Every posterior summary should be reported')
            self.assertEqual(summary.shape, (self.m,), msg='A posterior summary has the wrong dimensions')
            self.assertTrue(np.all(np.isfinite(np.asarray(summary))), msg='A posterior summary is not finite')

    def test_posterior_inference_reports_no_local_false_discovery_rate(self):

        self.summaries(self.prior)

        # The posterior is continuous, so it carries no mass at zero and there is no rate
        # to report rather than a rate of zero
        self.assertIsNone(self.prior.lfdr, msg='A prior without a null component should report no local false discovery rate')

    def test_posterior_inference_matches_the_closed_form(self):

        post_means, ci_lb, ci_ub, lfsr = self.summaries(self.prior)
        reference = self.exact_posterior(self.prior)

        self.assertTrue(np.allclose(post_means, reference[0], atol=1E-6), msg='The posterior means do not match the closed form')

        # The bounds are read off an empirical cumulative density on a bounded grid, so
        # they are only accurate to about the spacing of that grid
        self.assertTrue(np.allclose(ci_lb, reference[1], atol=1E-2), msg='The lower bounds do not match the closed form')
        self.assertTrue(np.allclose(ci_ub, reference[2], atol=1E-2), msg='The upper bounds do not match the closed form')

        self.assertTrue(np.allclose(lfsr, reference[3], atol=1E-2), msg='The local false sign rates do not match the closed form')

    def test_posterior_inference_is_the_conjugate_mean(self):

        post_means, _, _, _ = self.summaries(self.prior)

        # The whole prior of a gene is its slab, so the reported mean is the conjugate
        # posterior mean itself rather than a mixture of it with an atom
        kappa = self.design @ np.asarray(self.prior.kappa_hat)
        tau = self.design @ np.asarray(self.prior.tau_hat)

        variance = 1 / (1 / self.se**2 + 1 / tau**2)
        expected = variance * (self.beta_hat / self.se**2 + kappa / tau**2)

        self.assertTrue(np.allclose(post_means, expected, atol=1E-6), msg='The posterior mean is not the conjugate posterior mean')

    def test_posterior_inference_shrinks_towards_the_predicted_mean(self):

        post_means, _, _, _ = self.summaries(self.prior)

        post_means = np.asarray(post_means)
        predicted = self.design @ np.asarray(self.prior.kappa_hat)

        # A gene is shrunk towards the mean of the sets it belongs to, and nothing pulls
        # it further, so the mean stays between the observation and the prediction
        lower = np.minimum(self.beta_hat, predicted)
        upper = np.maximum(self.beta_hat, predicted)

        self.assertTrue(np.all(post_means >= lower - 1E-6), msg='Posterior means should not fall below the observation and the prediction')
        self.assertTrue(np.all(post_means <= upper + 1E-6), msg='Posterior means should not rise above the observation and the prediction')

    def test_posterior_inference_shrinkage_varies_by_set(self):

        self.summaries(self.prior)

        kappa_hat = np.asarray(self.prior.kappa_hat)
        tau_hat = np.asarray(self.prior.tau_hat)

        predicted = self.design @ kappa_hat
        prior_sd = self.design @ tau_hat

        variance = 1 / (1 / self.se**2 + 1 / prior_sd**2)
        posterior_mean = variance * (self.beta_hat / self.se**2 + predicted / prior_sd**2)

        # A gene whose observation already sits on the prediction is left out, since the
        # fraction it retains is zero over zero
        gap = self.beta_hat - predicted
        resolved = np.abs(gap) > 0.1

        retained = (posterior_mean - predicted)[resolved] / gap[resolved]

        # Every gene keeps the fraction of its observation that the width of its own prior
        # allows, so the fraction differs by set. A prior with a shared standard deviation
        # could not produce this
        expected = (prior_sd**2 / (prior_sd**2 + self.se**2))[resolved]

        self.assertTrue(np.allclose(retained, expected, atol=1E-2), msg='The shrinkage does not match the per-set prior variance')

        by_set = np.array([
            expected[self.group[resolved] == index].mean() for index in range(self.p)
        ])

        self.assertListEqual(
            list(np.argsort(by_set)), list(np.argsort(self.tau)),
            msg='The sets should be shrunk in the order of their standard deviations'
        )

    def test_posterior_inference_depends_on_the_gene_sets(self):

        post_means, _, _, _ = self.summaries(self.prior)

        shuffled = jnp.asarray(self.design[self.generator.permutation(self.m)])
        shuffled_means, _, _, _ = self.summaries(self.prior, X=shuffled)

        # The memberships enter both the prior mean and the prior standard deviation, so
        # reassigning them to different genes has to change the posterior. This is what
        # separates this prior from a shared one
        self.assertGreater(float(np.abs(np.asarray(post_means) - np.asarray(shuffled_means)).max()), 1E-2, msg='The posterior does not depend on the indicator matrix')

        # And the shuffled memberships are still handled exactly
        reference = self.exact_posterior(self.prior, X=shuffled)

        self.assertTrue(np.allclose(shuffled_means, reference[0], atol=1E-6), msg='The posterior means do not match the closed form for permuted memberships')

    def test_posterior_inference_is_monotone_within_a_set(self):

        post_means, _, _, _ = self.summaries(self.prior)

        post_means = np.asarray(post_means)

        # Genes in one set share a prior, so within a set the posterior mean has to
        # increase in the observation. Across sets it need not, since a gene in a wider
        # set keeps more of a smaller observation
        for index in range(self.p):

            members = self.group == index
            order = np.argsort(self.beta_hat[members])

            self.assertTrue(np.all(np.diff(post_means[members][order]) >= -1E-6), msg='The posterior mean is not increasing in the observation within a set')

    def test_posterior_inference_credible_intervals(self):

        post_means, ci_lb, ci_ub, _ = self.summaries(self.prior)

        self.assertTrue(np.all(np.asarray(ci_lb) <= np.asarray(ci_ub)), msg='Credible interval lower bounds should be less than upper bounds')

        # The posterior is symmetric about its mean, so the mean is the centre of its own
        # interval rather than merely inside it
        self.assertTrue(np.all(np.asarray(post_means) >= np.asarray(ci_lb)), msg='Posterior means should be greater than the lower bound')
        self.assertTrue(np.all(np.asarray(post_means) <= np.asarray(ci_ub)), msg='Posterior means should be smaller than the upper bound')

        centre = (np.asarray(ci_lb) + np.asarray(ci_ub)) / 2

        self.assertTrue(np.allclose(np.asarray(post_means), centre, atol=1E-2), msg='The posterior mean should be the centre of its own interval')

    def test_posterior_inference_credible_intervals_widen_with_coverage(self):

        _, narrow_lb, narrow_ub, _ = self.summaries(self.prior, ci_coverage=0.5)
        _, wide_lb, wide_ub, _ = self.summaries(self.prior, ci_coverage=0.99)

        # Nothing collapses an interval onto a point, so wider coverage widens every one
        # of them rather than most
        self.assertTrue(np.all(np.asarray(wide_lb) < np.asarray(narrow_lb)), msg='Wider coverage should lower the lower bound')
        self.assertTrue(np.all(np.asarray(wide_ub) > np.asarray(narrow_ub)), msg='Wider coverage should raise the upper bound')

    def test_posterior_inference_credible_intervals_widen_with_the_prior(self):

        _, ci_lb, ci_ub, _ = self.summaries(self.prior)

        width = np.asarray(ci_ub) - np.asarray(ci_lb)

        # A wider prior leaves a wider posterior, so the intervals are not the same width
        # for every gene the way a shared standard deviation would make them
        self.assertGreater(float(width.std()), 1E-2, msg='The interval widths should vary across genes')

        # Every interval is the conjugate normal interval of the prior of its own gene
        tau = self.design @ np.asarray(self.prior.tau_hat)
        posterior_sd = np.sqrt(1 / (1 / self.se**2 + 1 / tau**2))

        quantile = sp.stats.norm.ppf(0.975)

        self.assertTrue(
            np.allclose(width, 2 * quantile * posterior_sd, atol=2E-2),
            msg='An interval is not the conjugate interval of the prior of its gene'
        )

        # And that interval widens with the standard deviation of the set, which is what
        # orders the sets
        self.assertListEqual(
            list(np.argsort(np.asarray(self.prior.tau_hat))), list(np.argsort(self.tau)),
            msg='The widths should be ordered by the standard deviation of the set'
        )

    def test_posterior_inference_credible_intervals_cover_the_truth(self):

        for coverage in [0.5, 0.95]:

            _, ci_lb, ci_ub, _ = self.summaries(self.prior, ci_coverage=coverage)

            covered = np.mean((self.beta >= np.asarray(ci_lb)) & (self.beta <= np.asarray(ci_ub)))

            self.assertAlmostEqual(float(covered), coverage, delta=0.03, msg='The credible intervals are not calibrated')

    def test_posterior_inference_credible_intervals_are_calibrated_within_each_set(self):

        _, ci_lb, ci_ub, _ = self.summaries(self.prior)

        ci_lb = np.asarray(ci_lb)
        ci_ub = np.asarray(ci_ub)

        # Coverage averaged over all the genes could hide one set being too wide and
        # another too narrow, which is exactly the failure a shared standard deviation
        # would produce
        for index in range(self.p):

            members = self.group == index
            covered = np.mean(
                (self.beta[members] >= ci_lb[members]) & (self.beta[members] <= ci_ub[members])
            )

            self.assertAlmostEqual(float(covered), 0.95, delta=0.04, msg='The credible intervals are not calibrated within a set')

    def test_posterior_inference_local_false_sign_rate_matches_the_closed_form(self):

        _, _, _, lfsr = self.summaries(self.prior)

        reference = self.exact_posterior(self.prior)[3]

        self.assertTrue(np.allclose(np.asarray(lfsr), reference, atol=1E-2), msg='The local false sign rate does not match the closed form')

    def test_posterior_inference_local_false_sign_rate(self):

        post_means, _, _, lfsr = self.summaries(self.prior)

        lfsr = np.asarray(lfsr)

        self.assertTrue(np.all((lfsr >= -1E-8) & (lfsr <= 1.0 + 1E-8)), msg='The local false sign rate should be a probability')

        # Without an atom at zero the two masses on either side of it overlap only on the
        # grid cell that straddles zero, so the smaller of them cannot exceed one half by
        # more than that cell's mass
        self.assertTrue(np.all(lfsr <= 0.5 + 1E-2), msg='A continuous posterior should not have a local false sign rate above one half')

        magnitude = np.abs(np.asarray(post_means))
        far = magnitude > np.percentile(magnitude, 75)
        near = magnitude < np.percentile(magnitude, 25)

        self.assertLess(float(lfsr[far].mean()), float(lfsr[near].mean()), msg='Genes further from zero should be more certain of their sign')

    def test_posterior_inference_is_numerically_stable(self):

        # A curve can be offset by a very large constant, which would underflow if the
        # evidence were accumulated outside of log space
        prior, converged = self.fitted_prior(log_f=self.log_likelihood_offset)

        self.assertTrue(converged, msg='The fit did not converge on offset curves')

        post_means, ci_lb, ci_ub, lfsr = self.summaries(
            prior, log_f=self.log_likelihood_offset
        )

        self.assertFalse(np.isnan(np.asarray(post_means)).any(), msg='NaN values detected for extremely small log-likelihood values')
        self.assertTrue(np.all(np.asarray(ci_lb) <= np.asarray(ci_ub)), msg='Credible interval lower bounds should be less than upper bounds')
        self.assertTrue(np.all(np.asarray(post_means) >= np.asarray(ci_lb)), msg='Posterior means should be greater than the lower bound')
        self.assertTrue(np.all(np.asarray(post_means) <= np.asarray(ci_ub)), msg='Posterior means should be smaller than the upper bound')

        self.assertFalse(np.isnan(np.asarray(lfsr)).any(), msg='NaN values detected in the local false sign rate')

        unshifted, *_ = self.summaries(self.prior)

        self.assertTrue(np.allclose(post_means, unshifted, atol=1E-8), msg='A per-gene offset moved the posterior means')


class TestGeneSetPriorLatentScale(GeneSetPriorTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.prior, cls.converged = cls.fitted_prior(latent_omega=0.1)

    def test_fit(self):

        self.assertTrue(self.converged, msg='The fitting procedure did not converge on the latent scale')

        self.assertEqual(self.prior.kappa_hat.shape, (self.p,), msg='There should be one mean contribution per gene set')
        self.assertTrue(np.all(np.isfinite(np.asarray(self.prior.kappa_hat))), msg='The mean contributions are not finite')
        self.assertTrue(np.all(np.asarray(self.prior.tau_hat) >= self.prior.tau_floor), msg='Every standard deviation contribution should be at least the floor')
        self.assertFalse(bool(np.any(np.asarray(self.prior.tau_floored))), msg='No contribution should rest on the floor on the latent scale')

        self.assertTrue(np.all(np.isfinite(np.asarray(self.prior.kappa_se))), msg='The mean standard errors are not finite')
        self.assertTrue(np.all(np.isfinite(np.asarray(self.prior.tau_se))), msg='The standard deviation standard errors are not finite')

    def test_fit_keeps_the_sign_of_the_mean_contributions(self):

        # The transform is monotone and maps zero to zero, so a set that raises the effect
        # size on one scale raises it on the other
        signed = np.flatnonzero(self.kappa)

        self.assertTrue(
            np.all(np.sign(np.asarray(self.prior.kappa_hat))[signed] == np.sign(self.kappa)[signed]),
            msg='A mean contribution changed sign on the latent scale'
        )

    def test_fit_keeps_the_order_of_the_widths(self):

        # The transform is common to every gene, so it cannot reorder the sets by width
        self.assertListEqual(
            list(np.argsort(np.asarray(self.prior.tau_hat))), list(np.argsort(self.tau)),
            msg='The latent scale reordered the sets by their standard deviation'
        )

    def test_posterior_inference(self):

        post_means, ci_lb, ci_ub, lfsr = self.summaries(self.prior)

        self.assertTrue(np.all(np.isfinite(np.asarray(post_means))), msg='The posterior means are not finite')
        self.assertTrue(np.all(np.asarray(ci_lb) <= np.asarray(ci_ub)), msg='Credible interval lower bounds should be less than upper bounds')
        self.assertTrue(np.all(np.asarray(post_means) >= np.asarray(ci_lb)), msg='Posterior means should be greater than the lower bound')
        self.assertTrue(np.all(np.asarray(post_means) <= np.asarray(ci_ub)), msg='Posterior means should be smaller than the upper bound')

        self.assertTrue(np.all((np.asarray(lfsr) >= -1E-8) & (np.asarray(lfsr) <= 1.0 + 1E-8)), msg='The local false sign rate should be a probability')

    def test_the_statistic_is_reported_on_the_latent_scale(self):

        # The prior is evaluated at the transformed effect sizes and corrected by the
        # Jacobian, and the null is still an effect size of zero, which the transform
        # leaves where it is
        statistic = np.asarray(self.prior.squared_effect_lrt)

        self.assertEqual(statistic.shape, (self.p,), msg='There should be one statistic per gene set')
        self.assertTrue(np.all(statistic > 0.0), msg='Every set of the fixture carries signal, so every statistic should be positive')

        log_p = np.asarray(self.prior.squared_effect_log_p)

        self.assertTrue(np.all(np.isfinite(log_p)), msg='Every p-value should be finite on the latent scale')
        self.assertTrue(np.all(log_p < np.log(1E-10)), msg='Every set of the fixture should be significant')

    def test_the_statistic_orders_the_sets_on_the_latent_scale(self):

        # The transform is monotone and shared by every set, so it does not reorder them
        truth = self.kappa**2 + self.tau**2

        self.assertListEqual(
            list(np.argsort(np.asarray(self.prior.squared_effect_lrt))), list(np.argsort(truth)),
            msg='The statistic does not order the sets on the latent scale'
        )

    def test_differs_from_the_log_odds_scale(self):

        log_odds_prior, _ = self.fitted_prior()

        latent, *_ = self.summaries(self.prior)
        log_odds, *_ = self.summaries(log_odds_prior)

        # The prior is evaluated on the latent scale and corrected by the Jacobian of the
        # transform, so the posterior it implies is not the log-odds one
        self.assertGreater(float(np.abs(np.asarray(latent) - np.asarray(log_odds)).max()), 1E-2, msg='The latent scale should give a different posterior')


if __name__ == '__main__':

    unittest.main()
