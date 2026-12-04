import unittest

import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np

from rvlrs import (
    LinearInterp,
    ScoreEB,
    ScoreGMM,
    ScoreRVLRS,
    ScoreSumStats,
    SinhTrapezoidInfIntegrator
)
from rvlrs.covariates import EBDiagnostics
from rvlrs.inference import (
    ASHHalfNormalPrior,
    ASHPrior,
    GeneSetPrior,
    LinearGeneBayesPrior,
    LinearPrior,
    NormalPrior,
    SpikeAndSlabGammaPrior,
    SpikeAndSlabNormalPrior
)
from rvlrs.simulation import Simulation


class ReprTestCase(unittest.TestCase):

    r'''Shared assertions for the `__repr__` of every class in the package.

    A repr is only useful if it identifies the object and summarizes its state, so every
    check here is of the same shape: the class name is present, the fields that matter are
    present, and nothing is left as the default `object.__repr__`, which would show a
    memory address instead.
    '''

    def assert_repr(self, obj, *fragments):

        r'''Asserts that the repr names the class and contains every fragment.

        Args:
            obj (object): The object whose repr is checked.
            fragments (tuple): Substrings that the repr has to contain.
        '''

        text = repr(obj)

        self.assertNotIn('object at 0x', text, msg=f'{type(obj).__name__} still uses the default repr')
        self.assertTrue(
            text.startswith(f'{type(obj).__name__}('),
            msg=f'The repr should start with the class name, got {text}'
        )
        self.assertTrue(text.endswith(')'), msg=f'The repr should be closed, got {text}')

        for fragment in fragments:
            self.assertIn(fragment, text, msg=f'Expected {fragment!r} in the repr, got {text}')


class TestIntegratorRepr(ReprTestCase):

    def test_sinh_trapezoid_inf_integrator(self):

        integrator = SinhTrapezoidInfIntegrator(201, T=4)

        self.assert_repr(integrator, 'N=201', 'T=4', 'int_domain=(')


class TestSumStatsRepr(ReprTestCase):

    @classmethod
    def setUpClass(cls):

        cls.marker = np.array(['a', 'b', 'c'])
        cls.beta_hat = np.array([0.1, -0.2, 0.3])
        cls.se_hat = np.array([1.0, 1.1, 1.2])
        cls.R = np.array([5, 9, 20])
        cls.chrom = np.array(['1', '2', 'X'])

    def test_sum_stats(self):

        sum_stats = ScoreSumStats(self.marker, self.chrom, self.beta_hat, self.se_hat, self.R, n=10_000)

        self.assert_repr(sum_stats, 'm=3', 'n=10000', 'R=[5, 20]', 'n_chrom=3', 'A=False', 'firth=False')

    def test_sum_stats_optional_fields(self):

        sum_stats = ScoreSumStats(
            self.marker, self.chrom, self.beta_hat, self.se_hat, self.R, n=10_000,
            A=np.array([1.0, 2.0, 3.0]), firth=np.array([True, False, True])
        )

        self.assert_repr(sum_stats, 'A=True', 'firth=True')


class TestScoreRepr(ReprTestCase):

    @staticmethod
    def sum_stats():

        # A fresh object per test, since the parameters the repr reports are set on the
        # summary statistics rather than on the objects that read them
        return ScoreSumStats(
            np.array(['a', 'b', 'c']), np.array(['1', '2', '3']),
            np.array([0.1, -0.2, 0.3]), np.array([1.0, 1.1, 1.2]), np.array([5, 9, 20]),
            n=10_000
        )

    @staticmethod
    def fitted_eb(sum_stats):

        # The global and local parameters are set directly, since the reprs only read them
        # and fitting them is far more expensive than the property under test. The counts
        # are matched on the markers, since the summary statistics are sorted on
        # construction. With these counts, gene a is the only one the EB likelihood cannot
        # represent
        A = {'a': 1, 'b': 2, 'c': 3, 'd': 1}

        sum_stats.omega_hat = 0.1
        sum_stats.sigma2_eta_hat = 0.25
        sum_stats.A = jnp.array([A[marker] for marker in sum_stats.marker])
        sum_stats.eta_bar_hat = jnp.zeros(sum_stats.m)

        eb = ScoreEB(sum_stats)
        eb.fit_simple_eb(verbose=False)

        return eb

    def test_eb_unfitted(self):

        eb = ScoreEB(self.sum_stats())

        self.assert_repr(
            eb, 'm=3', 'R=[5, 20]', 'local_params=False', 'eb_params=False'
        )
        self.assertNotIn('omega_hat', repr(eb), msg='An unfitted object should not report global parameters')

    def test_eb_fitted(self):

        sum_stats = self.sum_stats()

        # The global and local parameters are set directly, since the repr only reads them
        # and fitting them is far more expensive than the property under test
        sum_stats.omega_hat = 0.1
        sum_stats.sigma2_eta_hat = 0.25
        sum_stats.A = jnp.zeros(3)
        sum_stats.eta_bar_hat = jnp.zeros(3)

        eb = ScoreEB(sum_stats)
        eb.eta_prior_hat = jnp.zeros(3)

        self.assert_repr(
            eb, 'omega_hat=0.1', 'sigma2_eta_hat=0.25', 'local_params=True', 'eb_params=True'
        )

    def test_rvlrs(self):

        rvlrs = ScoreRVLRS(self.fitted_eb(self.sum_stats()), verbose=False)

        self.assert_repr(rvlrs, 'n_studies=1', 'm=3', 'R=[5, 20]', 'n_eb_feasible=2')

    def test_rvlrs_several_studies(self):

        # The second study shares gene c and adds gene d. The range of the carrier counts
        # runs over the genes each study reports, so the zeros left where a study does not
        # report a gene are not counted in it
        second = ScoreSumStats(
            np.array(['c', 'd']), np.array(['3', '4']), np.array([0.3, 0.0]),
            np.array([1.2, 1.5]), np.array([25, 7]), n=10_000
        )

        rvlrs = ScoreRVLRS(self.fitted_eb(self.sum_stats()), self.fitted_eb(second), verbose=False)

        self.assert_repr(rvlrs, 'n_studies=2', 'm=4', 'R=[5, 25]', 'n_eb_feasible=3')

    def test_gmm(self):

        sum_stats = self.sum_stats()
        gmm = ScoreGMM(sum_stats, inf_R=10, verbose=False)

        # Only the two markers at or below the inference MAC are used
        self.assert_repr(gmm, 'm=2', 'R=[5, 10]', 'fitted=False')

        sum_stats.omega_hat = 0.1

        self.assert_repr(gmm, 'fitted=True')


class TestInterpRepr(ReprTestCase):

    @classmethod
    def setUpClass(cls):

        cls.eval_grid = np.linspace(-5, 5, 20)
        cls.log_lik = -(cls.eval_grid.reshape(1, -1) - np.array([0.3, -1.0, 0.0]).reshape(-1, 1))**2

    def test_linear_interp(self):

        interp = LinearInterp(self.eval_grid, self.log_lik)

        self.assert_repr(interp, 'm=3', 'n=20', 'fitted=False')

        interp.fit()

        self.assert_repr(interp, 'fitted=True')


class TestSimulationRepr(ReprTestCase):

    @classmethod
    def setUpClass(cls):

        cls.simulation = Simulation(200, 20, 3, 0.1, min_R=5, max_R=5, seed=42)

    def test_simulation_unsimulated(self):

        self.assert_repr(
            self.simulation, 'n=200', 'm=20', 'p=3', 'omega=0.1', 'R=[5, 5]', 'unsimulated'
        )

    def test_simulation_logistic(self):

        # The phenotypes are the only thing the repr reads, so they are set directly rather
        # than by writing a full set of `plink` files to disk
        simulation = Simulation(200, 20, 3, 0.1, min_R=5, max_R=5, seed=42)
        simulation.Y = np.zeros((200, 4))

        self.assert_repr(simulation, 'logistic', 'n_pheno=4')

    def test_simulation_liability_threshold(self):

        simulation = Simulation(200, 20, 3, 0.1, min_R=5, max_R=5, seed=42)
        simulation.Y = np.zeros((200, 4))
        simulation.Y_star = np.zeros((200, 4))

        self.assert_repr(simulation, 'liability threshold', 'n_pheno=4')


class TestEBDiagnosticsRepr(ReprTestCase):

    def test_diagnostics(self):

        diagnostics = EBDiagnostics(
            gene_mask=jnp.arange(3),
            R=jnp.array([2, 2, 3]),
            R_max=jnp.array([4, 4, 4]),
            accept_prob=jnp.full((3, 2, 5), 0.8),
            step_size=jnp.full((3, 2), 0.1),
            start_error=jnp.zeros((3, 2)),
            eta_samples={4: jnp.zeros((3, 2, 5, 4))},
            stratum_genes={4: jnp.arange(3)}
        )

        self.assert_repr(
            diagnostics, 'n_genes=3', 'n_strata=1', 'num_chains=2', 'num_samples=5'
        )


class TestPriorRepr(ReprTestCase):

    r'''Reprs of the priors in `rvlrs.inference`.

    None of these priors are fit here. Fitting is covered by the test case of each prior,
    and it is orders of magnitude more expensive than the repr, so the parameters of a fit
    are assembled directly and only the formatting is checked. The standard errors are
    filled in with plausible values, since a repr reports the estimates alone.
    '''

    M = 100
    INT_POINTS = 25

    def test_normal_prior(self):

        prior = NormalPrior(self.M, int_points=self.INT_POINTS)

        self.assert_repr(prior, 'm=100', 'latent_omega=None', 'fitted=False', 'inferred=False')

        prior.theta_hat = jnp.array([-0.5, jnp.log(0.8)])
        prior.inv_obs_info = jnp.diag(jnp.array([0.05**2, 0.05**2]))

        self.assert_repr(prior, 'mu_hat=-0.5', 'sigma_hat=0.8')

    def test_normal_prior_latent_scale(self):

        prior = NormalPrior(self.M, latent_omega=0.1, int_points=self.INT_POINTS)

        self.assert_repr(prior, 'latent_omega=0.1')

    def test_spike_and_slab_normal_prior(self):

        prior = SpikeAndSlabNormalPrior(self.M, int_points=self.INT_POINTS)

        self.assert_repr(prior, 'm=100', 'fitted=False', 'inferred=False')

        prior.theta_hat = jnp.array([-0.5, jnp.log(0.8), jsp.special.logit(0.25)])
        prior.inv_obs_info = jnp.diag(jnp.full(3, 0.05**2))

        self.assert_repr(prior, 'mu_hat=-0.5', 'sigma_hat=0.8', 'pi_0_hat=0.25')

    def test_spike_and_slab_gamma_prior(self):

        prior = SpikeAndSlabGammaPrior(self.M, int_points=self.INT_POINTS)

        self.assert_repr(prior, 'm=100', 'fitted=False', 'inferred=False')

        prior.params_hat = jnp.array([
            jnp.log(0.5), jnp.log(1.5), jsp.special.logit(0.2), jsp.special.logit(0.25)
        ])
        prior.inv_obs_info = jnp.diag(jnp.full(4, 0.05**2))

        self.assert_repr(
            prior, 'alpha_hat=0.5', 'theta_hat=1.5', 'pi_pos_hat=0.2', 'pi_0_hat=0.25'
        )

    def test_linear_prior(self):

        prior = LinearPrior(self.M, int_points=self.INT_POINTS)

        self.assert_repr(prior, 'm=100', 'fitted=False', 'inferred=False')

        prior.theta_hat = jnp.append(jnp.zeros(4), jnp.log(0.8))
        prior.inv_obs_info = jnp.diag(jnp.full(5, 0.05**2))

        self.assert_repr(prior, 'p=4', 'sigma_hat=0.8')

    def test_gene_set_prior(self):

        prior = GeneSetPrior(self.M, int_points=self.INT_POINTS)

        self.assert_repr(prior, 'm=100', 'latent_omega=None', 'fitted=False', 'inferred=False')

        # The means and the standard deviations are each one per gene set here, so the
        # repr reports how many sets were fit rather than any single estimate
        prior.theta_hat = jnp.concatenate((
            jnp.zeros(4), jnp.full(4, jnp.log(0.8))
        ))
        prior.inv_obs_info = jnp.diag(jnp.full(8, 0.05**2))

        self.assert_repr(prior, 'p=4')

    def test_ash_prior(self):

        prior = ASHPrior(self.M, int_points=self.INT_POINTS, scales=np.array([0.1, 0.5, 1.0]))

        self.assert_repr(prior, 'm=100', 'n_scales=3', 'fitted=False', 'inferred=False')

        prior.pi_hat = jnp.ones(4) / 4

        self.assert_repr(prior, 'fitted=True')

    def test_ash_halfnormal_prior(self):

        prior = ASHHalfNormalPrior(
            self.M, int_points=self.INT_POINTS, scales=np.array([0.1, 0.5, 1.0])
        )

        self.assert_repr(prior, 'm=100', 'n_scales=3', 'fitted=False', 'inferred=False')

        prior.pi_hat = jnp.ones(7) / 7

        self.assert_repr(prior, 'fitted=True')

    def test_linear_gene_bayes_prior(self):

        prior = LinearGeneBayesPrior(self.M, folds=5, n_val_sets=1, int_points=self.INT_POINTS)

        self.assert_repr(prior, 'm=100', 'folds=5', 'n_val_sets=1', 'fitted=False', 'inferred=False')

        prior.params_hats = jnp.zeros((5, 7))

        self.assert_repr(prior, 'fitted=True')

    def test_posterior_state(self):

        # Every prior reports whether its posterior summaries are available, since
        # posterior inference stores them on the prior rather than returning them
        priors = [
            NormalPrior(self.M, int_points=self.INT_POINTS),
            SpikeAndSlabNormalPrior(self.M, int_points=self.INT_POINTS),
            SpikeAndSlabGammaPrior(self.M, int_points=self.INT_POINTS),
            LinearPrior(self.M, int_points=self.INT_POINTS),
            GeneSetPrior(self.M, int_points=self.INT_POINTS),
            ASHPrior(self.M, int_points=self.INT_POINTS, scales=np.array([0.1, 0.5, 1.0])),
            ASHHalfNormalPrior(self.M, int_points=self.INT_POINTS, scales=np.array([0.1, 0.5, 1.0])),
            LinearGeneBayesPrior(self.M, folds=5, n_val_sets=1, int_points=self.INT_POINTS)
        ]

        for prior in priors:

            with self.subTest(prior=type(prior).__name__):

                self.assert_repr(prior, 'inferred=False')

                prior.post_means = jnp.zeros(self.M)

                self.assert_repr(prior, 'inferred=True')


if __name__ == '__main__':
    unittest.main()
